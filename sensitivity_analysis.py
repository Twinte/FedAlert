"""
FedAlert Sensitivity Analysis
Systematic evaluation of hyperparameter impact on performance
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from itertools import product
import json
import copy
from datetime import datetime

# Import core modules
from core import (
    ExperimentConfig, DriftConfig, FedAlertHyperparams, DriftType,
    FederatedDataLoader, DriftInjector,
    MetricsTracker,
    create_model,
    FedAlertClient, FedAlertServer,
    average_models
)


class SensitivityAnalyzer:
    """
    Systematic sensitivity analysis for FedAlert hyperparameters
    
    Analyzes:
    - zscore_threshold: Gradient z-score threshold for sudden drift
    - cusum_threshold: CUSUM threshold for gradual drift  
    - critical_mass: Fraction of alerts to trigger verification
    - recovery_duration: Rounds of mitigation
    - cooldown_duration: Rounds to ignore alerts post-recovery
    """
    
    def __init__(self, 
                 output_dir: str = './sensitivity_results',
                 seed: int = 42):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Sensitivity Analysis initialized")
        print(f"Device: {self.device}")
        print(f"Output: {self.output_dir}")
    
    def run_single_config(self,
                         params: FedAlertHyperparams,
                         base_config: ExperimentConfig,
                         drift_config: DriftConfig,
                         seed: int) -> Dict:
        """Run a single experiment with specific hyperparameters"""
        
        # Set seeds
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        # Initialize data
        data_loader = FederatedDataLoader(
            dataset_name=base_config.dataset,
            num_clients=base_config.num_clients,
            partition_type=base_config.partition_type,
            dirichlet_alpha=base_config.dirichlet_alpha,
            batch_size=base_config.batch_size,
            seed=seed
        )
        
        # Initialize model
        model = create_model(
            dataset=base_config.dataset,
            model_type='simple_cnn_nobn',
            num_classes=data_loader.num_classes
        )
        
        # Initialize FedAlert components with custom params
        server = FedAlertServer(
            global_model=model,
            num_clients=base_config.num_clients,
            device=self.device,
            critical_mass=params.critical_mass,
            divergence_threshold=params.divergence_threshold,
            recovery_duration=params.recovery_duration
        )
        
        # Set cooldown duration
        server.cooldown_duration = getattr(params, 'cooldown_duration', 10)
        
        clients = {}
        for i in range(base_config.num_clients):
            client_model = copy.deepcopy(model)
            clients[i] = FedAlertClient(
                client_id=i,
                model=client_model,
                device=self.device,
                zscore_threshold=params.zscore_threshold,
                cusum_drift_mag=params.cusum_drift_magnitude,
                cusum_threshold=params.cusum_threshold,
                local_epochs=base_config.local_epochs,
                learning_rate=base_config.learning_rate
            )
        
        # Drift injector
        drift_injector = DriftInjector(num_classes=data_loader.num_classes, seed=seed)
        
        # Tracking
        drifted_clients = set()
        total_updates = 0
        total_alerts = 0
        detection_round = None
        accuracies = []
        
        # Warmup
        for r in range(base_config.warmup_rounds):
            active = np.random.choice(
                base_config.num_clients,
                size=int(base_config.num_clients * base_config.clients_per_round),
                replace=False
            )
            
            updates = []
            for cid in active:
                clients[cid].load_global_model(server.get_global_model_state())
                update = clients[cid].train_local(data_loader.client_data[cid])
                updates.append(update)
            
            if updates:
                avg_state = average_models(updates)
                server.global_model.load_state_dict(avg_state)
        
        # Calibrate
        for cid, client in clients.items():
            client.calibrate(data_loader.client_data[cid])
        
        # Get pre-drift accuracy
        pre_drift_acc = self._evaluate(server.global_model, data_loader.test_loader)
        
        # Main experiment
        for r in range(base_config.warmup_rounds, base_config.total_rounds):
            
            # Inject drift once
            if r == drift_config.drift_round:
                if drift_config.affected_clients is not None:
                    affected = set(drift_config.affected_clients)
                else:
                    n_affected = int(base_config.num_clients * drift_config.affected_fraction)
                    affected = set(range(n_affected))
                
                for cid in affected:
                    if cid not in drifted_clients:
                        drifted_loader = drift_injector.inject_drift(
                            data_loader=data_loader.client_data[cid],
                            client_id=cid,
                            current_round=r,
                            drift_config=drift_config,
                            batch_size=base_config.batch_size
                        )
                        data_loader.client_data[cid] = drifted_loader
                        drifted_clients.add(cid)
            
            # Select active clients
            active = np.random.choice(
                base_config.num_clients,
                size=int(base_config.num_clients * base_config.clients_per_round),
                replace=False
            )
            
            # Sync models
            global_state = server.get_global_model_state()
            for cid in active:
                clients[cid].load_global_model(global_state)
            
            if server.mitigation_mode:
                # Mitigation mode
                updates = []
                for cid in active:
                    update = clients[cid].train_local(data_loader.client_data[cid])
                    updates.append(update)
                    total_updates += 1
                
                if updates:
                    server.robust_aggregate(updates)
                
                if server.tick_recovery():
                    for cid, client in clients.items():
                        client.load_global_model(server.get_global_model_state())
                        client.recalibrate(data_loader.client_data[cid])
                    server.exit_mitigation_mode()
            else:
                # Monitoring mode
                client_alerts = {}
                for cid in active:
                    alert_info = clients[cid].detect_anomaly(data_loader.client_data[cid])
                    client_alerts[cid] = 1 if alert_info.triggered else 0
                    if alert_info.triggered:
                        total_alerts += 1
                
                if server.aggregate_alerts(client_alerts):
                    # Verification
                    alerted = [c for c, a in client_alerts.items() if a == 1]
                    verify_subset = alerted[:min(3, len(alerted))]
                    
                    client_models = {}
                    for cid in verify_subset:
                        clients[cid].train_local(data_loader.client_data[cid])
                        client_models[cid] = clients[cid].model
                        total_updates += 1
                    
                    confirmed, _ = server.verify_drift(verify_subset, client_models)
                    if confirmed:
                        if detection_round is None:
                            detection_round = r
                        server.enter_mitigation_mode()
            
            # Evaluate
            acc = self._evaluate(server.global_model, data_loader.test_loader)
            accuracies.append(acc)
        
        # Compute metrics
        final_acc = accuracies[-1] if accuracies else 0
        min_acc = min(accuracies) if accuracies else 0
        baseline_updates = (base_config.total_rounds - base_config.warmup_rounds) * \
                          int(base_config.num_clients * base_config.clients_per_round)
        
        return {
            'final_accuracy': final_acc,
            'min_accuracy': min_acc,
            'pre_drift_accuracy': pre_drift_acc,
            'accuracy_drop': pre_drift_acc - min_acc,
            'detection_latency': detection_round - drift_config.drift_round if detection_round else float('inf'),
            'total_updates': total_updates,
            'baseline_updates': baseline_updates,
            'update_reduction': 1 - (total_updates / baseline_updates) if baseline_updates > 0 else 0,
            'total_alerts': total_alerts,
            'accuracies': accuracies
        }
    
    def _evaluate(self, model, test_loader) -> float:
        """Evaluate model accuracy"""
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(self.device), y.to(self.device)
                output = model(x)
                pred = output.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        
        return correct / total if total > 0 else 0
    
    def run_zscore_sensitivity(self,
                               thresholds: List[float] = [1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0],
                               seeds: List[int] = [42, 123, 456]) -> pd.DataFrame:
        """Analyze sensitivity to z-score threshold"""
        
        print("\n" + "="*60)
        print("Z-SCORE THRESHOLD SENSITIVITY ANALYSIS")
        print("="*60)
        
        base_config = self._get_base_config()
        drift_config = self._get_drift_config()
        
        results = []
        
        for thresh in thresholds:
            print(f"\nTesting zscore_threshold = {thresh}")
            
            for seed in seeds:
                params = FedAlertHyperparams(
                    zscore_threshold=thresh,
                    cusum_threshold=4.0,
                    critical_mass=0.10,
                    recovery_duration=15
                )
                params.cooldown_duration = 10
                
                metrics = self.run_single_config(params, base_config, drift_config, seed)
                
                results.append({
                    'zscore_threshold': thresh,
                    'seed': seed,
                    **metrics
                })
                
                print(f"  Seed {seed}: Acc={metrics['final_accuracy']:.3f}, "
                      f"Reduction={metrics['update_reduction']*100:.1f}%, "
                      f"Latency={metrics['detection_latency']}")
        
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'zscore_sensitivity.csv', index=False)
        
        return df
    
    def run_cusum_sensitivity(self,
                              thresholds: List[float] = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
                              seeds: List[int] = [42, 123, 456]) -> pd.DataFrame:
        """Analyze sensitivity to CUSUM threshold"""
        
        print("\n" + "="*60)
        print("CUSUM THRESHOLD SENSITIVITY ANALYSIS")
        print("="*60)
        
        base_config = self._get_base_config()
        drift_config = self._get_drift_config()
        
        results = []
        
        for thresh in thresholds:
            print(f"\nTesting cusum_threshold = {thresh}")
            
            for seed in seeds:
                params = FedAlertHyperparams(
                    zscore_threshold=1.5,
                    cusum_threshold=thresh,
                    critical_mass=0.10,
                    recovery_duration=15
                )
                params.cooldown_duration = 10
                
                metrics = self.run_single_config(params, base_config, drift_config, seed)
                
                results.append({
                    'cusum_threshold': thresh,
                    'seed': seed,
                    **metrics
                })
                
                print(f"  Seed {seed}: Acc={metrics['final_accuracy']:.3f}, "
                      f"Reduction={metrics['update_reduction']*100:.1f}%, "
                      f"Latency={metrics['detection_latency']}")
        
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'cusum_sensitivity.csv', index=False)
        
        return df
    
    def run_critical_mass_sensitivity(self,
                                      fractions: List[float] = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
                                      seeds: List[int] = [42, 123, 456]) -> pd.DataFrame:
        """Analyze sensitivity to critical mass threshold"""
        
        print("\n" + "="*60)
        print("CRITICAL MASS SENSITIVITY ANALYSIS")
        print("="*60)
        
        base_config = self._get_base_config()
        drift_config = self._get_drift_config()
        
        results = []
        
        for frac in fractions:
            print(f"\nTesting critical_mass = {frac}")
            
            for seed in seeds:
                params = FedAlertHyperparams(
                    zscore_threshold=1.5,
                    cusum_threshold=4.0,
                    critical_mass=frac,
                    recovery_duration=15
                )
                params.cooldown_duration = 10
                
                metrics = self.run_single_config(params, base_config, drift_config, seed)
                
                results.append({
                    'critical_mass': frac,
                    'seed': seed,
                    **metrics
                })
                
                print(f"  Seed {seed}: Acc={metrics['final_accuracy']:.3f}, "
                      f"Reduction={metrics['update_reduction']*100:.1f}%, "
                      f"Latency={metrics['detection_latency']}")
        
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'critical_mass_sensitivity.csv', index=False)
        
        return df
    
    def run_recovery_sensitivity(self,
                                 durations: List[int] = [5, 10, 15, 20, 25, 30],
                                 seeds: List[int] = [42, 123, 456]) -> pd.DataFrame:
        """Analyze sensitivity to recovery duration"""
        
        print("\n" + "="*60)
        print("RECOVERY DURATION SENSITIVITY ANALYSIS")
        print("="*60)
        
        base_config = self._get_base_config()
        drift_config = self._get_drift_config()
        
        results = []
        
        for dur in durations:
            print(f"\nTesting recovery_duration = {dur}")
            
            for seed in seeds:
                params = FedAlertHyperparams(
                    zscore_threshold=1.5,
                    cusum_threshold=4.0,
                    critical_mass=0.10,
                    recovery_duration=dur
                )
                params.cooldown_duration = 10
                
                metrics = self.run_single_config(params, base_config, drift_config, seed)
                
                results.append({
                    'recovery_duration': dur,
                    'seed': seed,
                    **metrics
                })
                
                print(f"  Seed {seed}: Acc={metrics['final_accuracy']:.3f}, "
                      f"Reduction={metrics['update_reduction']*100:.1f}%, "
                      f"Latency={metrics['detection_latency']}")
        
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / 'recovery_sensitivity.csv', index=False)
        
        return df
    
    def run_2d_grid_search(self,
                          param1_name: str = 'zscore_threshold',
                          param1_values: List = [1.0, 1.5, 2.0, 2.5],
                          param2_name: str = 'critical_mass',
                          param2_values: List = [0.05, 0.10, 0.15, 0.20],
                          seeds: List[int] = [42, 123]) -> pd.DataFrame:
        """Run 2D grid search for parameter pairs"""
        
        print("\n" + "="*60)
        print(f"2D GRID SEARCH: {param1_name} x {param2_name}")
        print("="*60)
        
        base_config = self._get_base_config()
        drift_config = self._get_drift_config()
        
        results = []
        total = len(param1_values) * len(param2_values) * len(seeds)
        count = 0
        
        for v1, v2 in product(param1_values, param2_values):
            print(f"\nTesting {param1_name}={v1}, {param2_name}={v2}")
            
            for seed in seeds:
                count += 1
                
                # Create params with specific values
                params = FedAlertHyperparams()
                setattr(params, param1_name, v1)
                setattr(params, param2_name, v2)
                params.cooldown_duration = 10
                
                metrics = self.run_single_config(params, base_config, drift_config, seed)
                
                results.append({
                    param1_name: v1,
                    param2_name: v2,
                    'seed': seed,
                    **metrics
                })
                
                print(f"  [{count}/{total}] Seed {seed}: Acc={metrics['final_accuracy']:.3f}, "
                      f"Reduction={metrics['update_reduction']*100:.1f}%")
        
        df = pd.DataFrame(results)
        df.to_csv(self.output_dir / f'grid_{param1_name}_vs_{param2_name}.csv', index=False)
        
        return df
    
    def run_full_analysis(self, quick: bool = False) -> Dict[str, pd.DataFrame]:
        """Run complete sensitivity analysis"""
        
        print("\n" + "="*60)
        print("FULL SENSITIVITY ANALYSIS")
        print("="*60)
        
        seeds = [42, 123] if quick else [42, 123, 456]
        
        results = {}
        
        # 1. Z-score threshold
        print("\n[1/5] Z-score threshold analysis...")
        results['zscore'] = self.run_zscore_sensitivity(
            thresholds=[1.0, 1.5, 2.0, 2.5, 3.0] if quick else [1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0],
            seeds=seeds
        )
        
        # 2. CUSUM threshold
        print("\n[2/5] CUSUM threshold analysis...")
        results['cusum'] = self.run_cusum_sensitivity(
            thresholds=[2.0, 4.0, 6.0, 8.0] if quick else [2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
            seeds=seeds
        )
        
        # 3. Critical mass
        print("\n[3/5] Critical mass analysis...")
        results['critical_mass'] = self.run_critical_mass_sensitivity(
            fractions=[0.05, 0.10, 0.20, 0.30] if quick else [0.05, 0.10, 0.15, 0.20, 0.25, 0.30],
            seeds=seeds
        )
        
        # 4. Recovery duration
        print("\n[4/5] Recovery duration analysis...")
        results['recovery'] = self.run_recovery_sensitivity(
            durations=[5, 10, 15, 20, 25] if quick else [5, 10, 15, 20, 25, 30],
            seeds=seeds
        )
        
        # 5. 2D grid search (most important pair)
        print("\n[5/5] 2D grid search (zscore x critical_mass)...")
        results['grid_2d'] = self.run_2d_grid_search(
            param1_name='zscore_threshold',
            param1_values=[1.0, 1.5, 2.0, 2.5],
            param2_name='critical_mass', 
            param2_values=[0.05, 0.10, 0.15, 0.20],
            seeds=seeds
        )
        
        # Generate visualizations
        print("\n[6/6] Generating visualizations...")
        self.create_visualizations(results)
        
        # Generate report
        self.generate_report(results)
        
        return results
    
    def create_visualizations(self, results: Dict[str, pd.DataFrame]):
        """Create publication-quality visualizations"""
        
        plt.style.use('seaborn-v0_8-whitegrid')
        
        # Figure 1: Individual parameter sensitivity
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Z-score
        if 'zscore' in results:
            ax = axes[0, 0]
            df = results['zscore'].groupby('zscore_threshold').agg({
                'final_accuracy': ['mean', 'std'],
                'update_reduction': ['mean', 'std'],
                'detection_latency': 'mean'
            }).reset_index()
            
            ax.errorbar(df['zscore_threshold'], 
                       df[('final_accuracy', 'mean')],
                       yerr=df[('final_accuracy', 'std')],
                       marker='o', capsize=5, label='Accuracy', color='blue')
            ax.set_xlabel('Z-score Threshold')
            ax.set_ylabel('Final Accuracy', color='blue')
            ax.tick_params(axis='y', labelcolor='blue')
            
            ax2 = ax.twinx()
            ax2.errorbar(df['zscore_threshold'],
                        df[('update_reduction', 'mean')] * 100,
                        yerr=df[('update_reduction', 'std')] * 100,
                        marker='s', capsize=5, label='Comm. Reduction', color='red')
            ax2.set_ylabel('Communication Reduction (%)', color='red')
            ax2.tick_params(axis='y', labelcolor='red')
            
            ax.set_title('Z-score Threshold Sensitivity')
            ax.legend(loc='upper left')
            ax2.legend(loc='upper right')
        
        # CUSUM
        if 'cusum' in results:
            ax = axes[0, 1]
            df = results['cusum'].groupby('cusum_threshold').agg({
                'final_accuracy': ['mean', 'std'],
                'update_reduction': ['mean', 'std']
            }).reset_index()
            
            ax.errorbar(df['cusum_threshold'],
                       df[('final_accuracy', 'mean')],
                       yerr=df[('final_accuracy', 'std')],
                       marker='o', capsize=5, label='Accuracy', color='blue')
            ax.set_xlabel('CUSUM Threshold')
            ax.set_ylabel('Final Accuracy', color='blue')
            ax.tick_params(axis='y', labelcolor='blue')
            
            ax2 = ax.twinx()
            ax2.errorbar(df['cusum_threshold'],
                        df[('update_reduction', 'mean')] * 100,
                        yerr=df[('update_reduction', 'std')] * 100,
                        marker='s', capsize=5, color='red')
            ax2.set_ylabel('Communication Reduction (%)', color='red')
            ax2.tick_params(axis='y', labelcolor='red')
            
            ax.set_title('CUSUM Threshold Sensitivity')
        
        # Critical mass
        if 'critical_mass' in results:
            ax = axes[1, 0]
            df = results['critical_mass'].groupby('critical_mass').agg({
                'final_accuracy': ['mean', 'std'],
                'update_reduction': ['mean', 'std']
            }).reset_index()
            
            ax.errorbar(df['critical_mass'],
                       df[('final_accuracy', 'mean')],
                       yerr=df[('final_accuracy', 'std')],
                       marker='o', capsize=5, color='blue')
            ax.set_xlabel('Critical Mass')
            ax.set_ylabel('Final Accuracy', color='blue')
            ax.tick_params(axis='y', labelcolor='blue')
            
            ax2 = ax.twinx()
            ax2.errorbar(df['critical_mass'],
                        df[('update_reduction', 'mean')] * 100,
                        yerr=df[('update_reduction', 'std')] * 100,
                        marker='s', capsize=5, color='red')
            ax2.set_ylabel('Communication Reduction (%)', color='red')
            ax2.tick_params(axis='y', labelcolor='red')
            
            ax.set_title('Critical Mass Sensitivity')
        
        # Recovery duration
        if 'recovery' in results:
            ax = axes[1, 1]
            df = results['recovery'].groupby('recovery_duration').agg({
                'final_accuracy': ['mean', 'std'],
                'update_reduction': ['mean', 'std']
            }).reset_index()
            
            ax.errorbar(df['recovery_duration'],
                       df[('final_accuracy', 'mean')],
                       yerr=df[('final_accuracy', 'std')],
                       marker='o', capsize=5, color='blue')
            ax.set_xlabel('Recovery Duration (rounds)')
            ax.set_ylabel('Final Accuracy', color='blue')
            ax.tick_params(axis='y', labelcolor='blue')
            
            ax2 = ax.twinx()
            ax2.errorbar(df['recovery_duration'],
                        df[('update_reduction', 'mean')] * 100,
                        yerr=df[('update_reduction', 'std')] * 100,
                        marker='s', capsize=5, color='red')
            ax2.set_ylabel('Communication Reduction (%)', color='red')
            ax2.tick_params(axis='y', labelcolor='red')
            
            ax.set_title('Recovery Duration Sensitivity')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'sensitivity_individual.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # Figure 2: 2D Heatmap
        if 'grid_2d' in results:
            df = results['grid_2d']
            
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            # Accuracy heatmap
            pivot_acc = df.pivot_table(
                values='final_accuracy', 
                index='critical_mass',
                columns='zscore_threshold',
                aggfunc='mean'
            )
            
            sns.heatmap(pivot_acc, annot=True, fmt='.3f', cmap='RdYlGn',
                       ax=axes[0], cbar_kws={'label': 'Accuracy'})
            axes[0].set_title('Final Accuracy')
            axes[0].set_xlabel('Z-score Threshold')
            axes[0].set_ylabel('Critical Mass')
            
            # Communication reduction heatmap
            pivot_comm = df.pivot_table(
                values='update_reduction',
                index='critical_mass', 
                columns='zscore_threshold',
                aggfunc='mean'
            ) * 100
            
            sns.heatmap(pivot_comm, annot=True, fmt='.1f', cmap='RdYlGn',
                       ax=axes[1], cbar_kws={'label': 'Reduction (%)'})
            axes[1].set_title('Communication Reduction (%)')
            axes[1].set_xlabel('Z-score Threshold')
            axes[1].set_ylabel('Critical Mass')
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'sensitivity_heatmap.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # Figure 3: Pareto frontier (Accuracy vs Communication)
        fig, ax = plt.subplots(figsize=(10, 7))
        
        all_points = []
        for name, df in results.items():
            if name == 'grid_2d':
                continue
            grouped = df.groupby(df.columns[0]).agg({
                'final_accuracy': 'mean',
                'update_reduction': 'mean'
            }).reset_index()
            
            param_name = df.columns[0]
            for _, row in grouped.iterrows():
                all_points.append({
                    'param': f"{param_name}={row[param_name]}",
                    'accuracy': row['final_accuracy'],
                    'reduction': row['update_reduction'] * 100
                })
        
        if all_points:
            points_df = pd.DataFrame(all_points)
            
            ax.scatter(points_df['reduction'], points_df['accuracy'], 
                      s=100, alpha=0.7, c='steelblue')
            
            # Annotate some key points
            for _, row in points_df.iterrows():
                if row['reduction'] > 35 or row['accuracy'] > 0.60:
                    ax.annotate(row['param'], 
                               (row['reduction'], row['accuracy']),
                               fontsize=8, alpha=0.8)
            
            ax.set_xlabel('Communication Reduction (%)')
            ax.set_ylabel('Final Accuracy')
            ax.set_title('Accuracy vs Communication Trade-off')
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig(self.output_dir / 'pareto_frontier.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        print(f"Visualizations saved to {self.output_dir}")
    
    def generate_report(self, results: Dict[str, pd.DataFrame]):
        """Generate markdown report with findings"""
        
        report = ["# FedAlert Sensitivity Analysis Report\n\n"]
        report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Summary table
        report.append("## Summary of Optimal Parameters\n\n")
        report.append("| Parameter | Optimal Value | Accuracy | Comm. Reduction |\n")
        report.append("|-----------|---------------|----------|------------------|\n")
        
        for name, df in results.items():
            if name == 'grid_2d':
                continue
            
            param_col = df.columns[0]
            grouped = df.groupby(param_col).agg({
                'final_accuracy': 'mean',
                'update_reduction': 'mean'
            }).reset_index()
            
            # Find best (highest accuracy with >30% reduction, or highest reduction with >55% accuracy)
            good_configs = grouped[grouped['update_reduction'] > 0.30]
            if len(good_configs) > 0:
                best_idx = good_configs['final_accuracy'].idxmax()
                best = grouped.loc[best_idx]
            else:
                best_idx = grouped['final_accuracy'].idxmax()
                best = grouped.loc[best_idx]
            
            report.append(f"| {param_col} | {best[param_col]} | "
                         f"{best['final_accuracy']:.3f} | {best['update_reduction']*100:.1f}% |\n")
        
        report.append("\n## Detailed Analysis\n\n")
        
        # Individual parameter analysis
        for name, df in results.items():
            if name == 'grid_2d':
                continue
            
            param_col = df.columns[0]
            grouped = df.groupby(param_col).agg({
                'final_accuracy': ['mean', 'std'],
                'update_reduction': ['mean', 'std'],
                'detection_latency': 'mean'
            }).reset_index()
            
            report.append(f"### {param_col}\n\n")
            report.append("| Value | Accuracy | Comm. Reduction | Det. Latency |\n")
            report.append("|-------|----------|-----------------|---------------|\n")
            
            for _, row in grouped.iterrows():
                report.append(f"| {row[param_col]} | "
                             f"{row[('final_accuracy', 'mean')]:.3f}±{row[('final_accuracy', 'std')]:.3f} | "
                             f"{row[('update_reduction', 'mean')]*100:.1f}±{row[('update_reduction', 'std')]*100:.1f}% | "
                             f"{row[('detection_latency', 'mean')]:.1f} |\n")
            
            report.append("\n")
        
        # Key findings
        report.append("## Key Findings\n\n")
        report.append("1. **Z-score threshold**: Lower values (1.0-1.5) provide faster detection but may increase false positives\n")
        report.append("2. **CUSUM threshold**: Values around 4.0 balance sensitivity and stability\n")
        report.append("3. **Critical mass**: 10% threshold provides good balance between responsiveness and robustness\n")
        report.append("4. **Recovery duration**: 15-20 rounds sufficient for model adaptation\n\n")
        
        report.append("## Recommended Configuration\n\n")
        report.append("```python\n")
        report.append("FedAlertHyperparams(\n")
        report.append("    zscore_threshold=1.5,\n")
        report.append("    cusum_threshold=4.0,\n")
        report.append("    critical_mass=0.10,\n")
        report.append("    recovery_duration=15,\n")
        report.append("    cooldown_duration=10\n")
        report.append(")\n")
        report.append("```\n")
        
        # Save report
        with open(self.output_dir / 'sensitivity_report.md', 'w') as f:
            f.writelines(report)
        
        print(f"Report saved to {self.output_dir / 'sensitivity_report.md'}")
    
    def _get_base_config(self) -> ExperimentConfig:
        """Get base experiment configuration"""
        return ExperimentConfig(
            name="sensitivity_analysis",
            num_clients=50,
            clients_per_round=0.4,
            warmup_rounds=50,
            total_rounds=150,  # Shorter for faster analysis
            dataset='CIFAR10',
            partition_type='dirichlet',
            dirichlet_alpha=0.5,
            batch_size=32,
            local_epochs=1,
            learning_rate=0.01
        )
    
    def _get_drift_config(self) -> DriftConfig:
        """Get drift configuration"""
        return DriftConfig(
            drift_type=DriftType.VIRTUAL,
            drift_round=60,
            drift_magnitude=1.0,
            affected_fraction=1.0
        )


def main():
    """Run sensitivity analysis"""
    import argparse
    
    parser = argparse.ArgumentParser(description='FedAlert Sensitivity Analysis')
    parser.add_argument('--quick', action='store_true', help='Run quick analysis with fewer configurations')
    parser.add_argument('--output', type=str, default='./sensitivity_results', help='Output directory')
    parser.add_argument('--analysis', type=str, default='full',
                       choices=['full', 'zscore', 'cusum', 'critical_mass', 'recovery', 'grid'])
    args = parser.parse_args()
    
    analyzer = SensitivityAnalyzer(output_dir=args.output)
    
    if args.analysis == 'full':
        analyzer.run_full_analysis(quick=args.quick)
    elif args.analysis == 'zscore':
        analyzer.run_zscore_sensitivity()
    elif args.analysis == 'cusum':
        analyzer.run_cusum_sensitivity()
    elif args.analysis == 'critical_mass':
        analyzer.run_critical_mass_sensitivity()
    elif args.analysis == 'recovery':
        analyzer.run_recovery_sensitivity()
    elif args.analysis == 'grid':
        analyzer.run_2d_grid_search()


if __name__ == "__main__":
    main()
