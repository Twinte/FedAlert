"""
FedAlert Unified Experiment Runner
Run comprehensive experiments with multiple strategies, seeds, and drift types
"""

import torch
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Set
from pathlib import Path
import json
import time
from datetime import datetime
import copy

# Import core modules
from core import (
    ExperimentConfig, DriftConfig, FedAlertHyperparams,
    FederatedDataLoader, DriftInjector, DriftType,
    MetricsTracker, MultiRunMetricsAggregator,
    create_model, clone_model,
    FedAlertSystem, FedAlertClient, FedAlertServer,
    create_baseline_system,
    FedAvgServer, FLAMEServer, FedDriftServer,
)


class ExperimentRunner:
    """
    Unified experiment runner for FedAlert evaluation
    
    Supports:
    - Multiple strategies (FedAlert, FedAvg, FLAME, FedDrift, etc.)
    - Multiple random seeds
    - Multiple drift types
    - Comprehensive metrics tracking
    """
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Setup output directory
        self.output_dir = Path(config.output_dir) / config.name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config
        config.save(str(self.output_dir / 'config.json'))
        
        print(f"Experiment: {config.name}")
        print(f"Device: {self.device}")
        print(f"Output: {self.output_dir}")
    
    def run_single_experiment(self,
                             strategy: str,
                             seed: int,
                             drift_configs: List[DriftConfig]) -> Tuple[MetricsTracker, Dict]:
        """
        Run a single experiment with specific strategy and seed
        
        Args:
            strategy: 'FedAlert', 'FedAvg', 'FLAME', 'FedDrift', 'ETFL', 'LossOnly'
            seed: Random seed
            drift_configs: List of drift configurations
        
        Returns:
            (metrics_tracker, results_dict)
        """
        # Set seeds
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
        
        # Initialize data
        data_loader = FederatedDataLoader(
            dataset_name=self.config.dataset,
            num_clients=self.config.num_clients,
            partition_type=self.config.partition_type,
            dirichlet_alpha=self.config.dirichlet_alpha,
            batch_size=self.config.batch_size,
            seed=seed
        )
        
        # Initialize model
        model = create_model(
            dataset=self.config.dataset,
            model_type='simple_cnn_nobn',
            num_classes=data_loader.num_classes
        )
        
        # Initialize drift injector
        drift_injector = DriftInjector(
            num_classes=data_loader.num_classes,
            seed=seed
        )
        
        # Compute which clients will be drifted at which rounds
        drifted_clients_by_round = {}
        for dc in drift_configs:
            if dc.affected_clients is not None:
                affected = set(dc.affected_clients)
            else:
                n_affected = int(self.config.num_clients * dc.affected_fraction)
                affected = set(range(n_affected))
            drifted_clients_by_round[dc.drift_round] = affected
        
        drift_rounds = list(drifted_clients_by_round.keys())
        
        # Initialize metrics tracker
        metrics_tracker = MetricsTracker(
            drift_rounds=drift_rounds,
            drifted_clients_by_round=drifted_clients_by_round,
            total_clients=self.config.num_clients
        )
        
        # Initialize strategy-specific components
        if strategy == 'FedAlert':
            system = FedAlertSystem(
                global_model=model,
                num_clients=self.config.num_clients,
                device=self.device,
                config=self.config.fedalert_params
            )
            server = system.server
            clients = system.clients
        else:
            server, clients = create_baseline_system(
                strategy=strategy,
                global_model=model,
                num_clients=self.config.num_clients,
                device=self.device,
                local_epochs=self.config.local_epochs,
                learning_rate=self.config.learning_rate,
            )
        
        # === WARMUP PHASE ===
        print(f"  Warmup ({self.config.warmup_rounds} rounds)...")
        for r in range(self.config.warmup_rounds):
            active_clients = self._select_active_clients()
            
            updates = []
            for cid in active_clients:
                clients[cid].load_global_model(server.get_global_model_state())
                
                if hasattr(clients[cid], 'train'):
                    update = clients[cid].train(data_loader.client_data[cid])
                elif hasattr(clients[cid], 'train_local'):
                    update = clients[cid].train_local(data_loader.client_data[cid])
                else:
                    continue
                    
                updates.append(update)
            
            if updates:
                server.aggregate(updates)
        
        # Calibrate FedAlert clients
        if strategy == 'FedAlert':
            for cid, client in clients.items():
                client.calibrate(data_loader.client_data[cid])
        elif strategy == 'LossOnly':
            for cid, client in clients.items():
                client.calibrate(data_loader.client_data[cid])
        
        # Record pre-drift accuracy
        pre_drift_acc, pre_drift_loss = self._evaluate(server, data_loader.test_loader)
        
        # Track which clients have been drifted to avoid re-drifting
        drifted_client_set: Set[int] = set()
        
        # === MAIN EXPERIMENT LOOP ===
        print(f"  Running {self.config.total_rounds - self.config.warmup_rounds} rounds...")
        
        baseline_updates_per_round = int(self.config.num_clients * self.config.clients_per_round)
        total_baseline_updates = 0
        
        for r in range(self.config.warmup_rounds, self.config.total_rounds):
            start_time = time.time()
            
            # Inject drift ONCE when the drift round is reached
            for dc in drift_configs:
                if r == dc.drift_round:  # Only inject at the exact drift round
                    # Determine affected clients
                    if dc.affected_clients is not None:
                        affected = set(dc.affected_clients)
                    else:
                        n_affected = int(self.config.num_clients * dc.affected_fraction)
                        affected = set(range(n_affected))
                    
                    # Apply drift to each affected client (only once)
                    for cid in affected:
                        if cid not in drifted_client_set:
                            current_loader = data_loader.client_data[cid]
                            drifted_loader = drift_injector.inject_drift(
                                data_loader=current_loader,
                                client_id=cid,
                                current_round=r,
                                drift_config=dc,
                                batch_size=self.config.batch_size
                            )
                            data_loader.client_data[cid] = drifted_loader
                            drifted_client_set.add(cid)
                    
                    print(f"    [Round {r}] Drift injected for {len(affected)} clients")
            
            # Update metrics tracker with current drift state
            metrics_tracker.currently_drifted_clients = drifted_client_set.copy()
            
            # Select active clients
            active_clients = self._select_active_clients()
            total_baseline_updates += len(active_clients)
            
            # Run strategy-specific round
            round_result = self._run_strategy_round(
                strategy=strategy,
                server=server,
                clients=clients,
                active_clients=active_clients,
                data_loader=data_loader,
                round_num=r
            )
            
            # Evaluate
            accuracy, loss = self._evaluate(server, data_loader.test_loader)
            
            # Record metrics
            metrics_tracker.record_round(
                round_num=r,
                global_accuracy=accuracy,
                global_loss=loss,
                client_alerts=round_result.get('alerts', {}),
                alert_types=round_result.get('alert_types', {}),
                model_updates_sent=round_result.get('model_updates_sent', 0),
                system_state=round_result.get('state', 'training'),
                wall_time=time.time() - start_time
            )
            
            # Progress logging
            if r % 10 == 0 or r == self.config.warmup_rounds:
                alerts = sum(round_result.get('alerts', {}).values())
                print(f"    Round {r}: Acc={accuracy:.4f}, Loss={loss:.4f}, "
                      f"Alerts={alerts}, State={round_result.get('state', 'N/A')}")
        
        # Compute final metrics
        final_summary = metrics_tracker.get_summary(baseline_updates=total_baseline_updates)
        final_summary['strategy'] = strategy
        final_summary['seed'] = seed
        final_summary['pre_drift_accuracy'] = pre_drift_acc
        
        return metrics_tracker, final_summary
    
    def _select_active_clients(self) -> List[int]:
        """Select active clients for this round"""
        n_active = int(self.config.num_clients * self.config.clients_per_round)
        return list(np.random.choice(
            self.config.num_clients, 
            size=n_active, 
            replace=False
        ))
    
    def _run_strategy_round(self,
                           strategy: str,
                           server,
                           clients: Dict,
                           active_clients: List[int],
                           data_loader: FederatedDataLoader,
                           round_num: int) -> Dict:
        """Run a single round for the given strategy"""
        
        result = {
            'model_updates_sent': 0,
            'alerts': {},
            'alert_types': {},
            'state': 'training'
        }
        
        if strategy == 'FedAvg':
            # Standard FedAvg: all active clients train
            updates = []
            for cid in active_clients:
                clients[cid].load_global_model(server.get_global_model_state())
                update = clients[cid].train(data_loader.client_data[cid])
                updates.append(update)
                result['model_updates_sent'] += 1
            
            if updates:
                server.aggregate(updates)
        
        elif strategy == 'FedAlert':
            # Use FedAlert's built-in round logic
            global_state = server.get_global_model_state()
            
            for cid in active_clients:
                clients[cid].load_global_model(global_state)
            
            if server.mitigation_mode:
                result['state'] = 'mitigating'
                updates = []
                for cid in active_clients:
                    update = clients[cid].train_local(data_loader.client_data[cid])
                    updates.append(update)
                    result['model_updates_sent'] += 1  # Only count in mitigation mode
                
                if updates:
                    server.robust_aggregate(updates)
                
                if server.tick_recovery():
                    result['state'] = 'recalibrating'
                    for cid, client in clients.items():
                        client.load_global_model(server.get_global_model_state())
                        client.recalibrate(data_loader.client_data[cid])
                    server.exit_mitigation_mode()
            else:
                # MONITORING MODE: Only 1-bit alerts, NO model updates
                result['state'] = 'monitoring'
                client_alerts = {}
                
                for cid in active_clients:
                    # Detection only uses local computation, no model upload
                    alert_info = clients[cid].detect_anomaly(data_loader.client_data[cid])
                    client_alerts[cid] = 1 if alert_info.triggered else 0
                    result['alerts'][cid] = alert_info.triggered
                    result['alert_types'][cid] = alert_info.alert_type
                
                # NOTE: In monitoring mode, model_updates_sent stays 0
                # Only 1-bit alerts are transmitted (tracked separately)
                
                if server.aggregate_alerts(client_alerts):
                    # VERIFICATION: Only now do we request model updates
                    alerted = [c for c, a in client_alerts.items() if a == 1]
                    verify_subset = alerted[:min(3, len(alerted))]
                    
                    client_models = {}
                    for cid in verify_subset:
                        clients[cid].train_local(data_loader.client_data[cid])
                        client_models[cid] = clients[cid].model
                        result['model_updates_sent'] += 1  # Verification cost
                    
                    confirmed, _ = server.verify_drift(verify_subset, client_models)
                    if confirmed:
                        result['state'] = 'drift_detected'
                        server.enter_mitigation_mode()
        
        elif strategy == 'FLAME':
            # FLAME with KS-test detection
            updates = []
            client_ids = []
            drift_detected = {}
            
            for cid in active_clients:
                clients[cid].load_global_model(server.get_global_model_state())
                detected, ks_stat = clients[cid].detect_drift(data_loader.client_data[cid])
                drift_detected[cid] = detected
                result['alerts'][cid] = detected
                
                update = clients[cid].train(data_loader.client_data[cid])
                updates.append(update)
                client_ids.append(cid)
                result['model_updates_sent'] += 1
            
            if updates:
                server.aggregate_with_drift_info(updates, client_ids, drift_detected)
        
        elif strategy == 'FedDrift':
            # FedDrift: cluster-based
            cluster_models = server.get_cluster_models()
            updates_by_cluster = {i: [] for i in range(len(cluster_models))}
            
            for cid in active_clients:
                clients[cid].set_cluster_models(cluster_models)
                cluster = clients[cid].select_cluster(data_loader.client_data[cid])
                cluster_id, update = clients[cid].train_selected_cluster(
                    data_loader.client_data[cid]
                )
                updates_by_cluster[cluster_id].append(update)
                result['model_updates_sent'] += 1
            
            server.aggregate_all_clusters(updates_by_cluster)
        
        elif strategy == 'ETFL':
            # Event-triggered FL
            updates = []
            for cid in active_clients:
                clients[cid].load_global_model(server.get_global_model_state())
                should_send, update = clients[cid].train_and_check_trigger(
                    data_loader.client_data[cid]
                )
                if should_send and update is not None:
                    updates.append(update)
                    result['model_updates_sent'] += 1
            
            if updates:
                server.aggregate(updates)
        
        elif strategy == 'LossOnly':
            # Loss-only detection
            updates = []
            for cid in active_clients:
                clients[cid].load_global_model(server.get_global_model_state())
                detected, zscore = clients[cid].detect_drift(data_loader.client_data[cid])
                result['alerts'][cid] = detected
                
                update = clients[cid].train(data_loader.client_data[cid])
                updates.append(update)
                result['model_updates_sent'] += 1
            
            if updates:
                server.aggregate(updates)
        
        return result
    
    def _evaluate(self, server, test_loader) -> Tuple[float, float]:
        """Evaluate global model"""
        if hasattr(server, 'global_model'):
            model = server.global_model
        elif hasattr(server, 'cluster_models'):
            # For FedDrift, use first cluster model
            model = server.cluster_models[0]
        else:
            return 0.0, 0.0
        
        model.eval()
        correct = 0
        total = 0
        total_loss = 0.0
        
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(self.device), y.to(self.device)
                output = model(x)
                loss = torch.nn.functional.cross_entropy(output, y)
                total_loss += loss.item() * y.size(0)
                
                pred = output.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        
        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / total if total > 0 else 0.0
        
        return accuracy, avg_loss
    
    def run_comparison(self, 
                      strategies: List[str] = None,
                      drift_configs: List[DriftConfig] = None) -> pd.DataFrame:
        """
        Run comparison across multiple strategies and seeds
        
        Args:
            strategies: List of strategies to compare
            drift_configs: Drift configurations (uses config default if None)
        
        Returns:
            DataFrame with aggregated results
        """
        if strategies is None:
            strategies = ['FedAlert', 'FedAvg', 'FLAME', 'LossOnly']
        
        if drift_configs is None:
            drift_configs = self.config.drift_configs
        
        all_results = []
        aggregators = {s: MultiRunMetricsAggregator() for s in strategies}
        
        for strategy in strategies:
            print(f"\n{'='*60}")
            print(f"Strategy: {strategy}")
            print(f"{'='*60}")
            
            for seed in self.config.seeds:
                print(f"\n  Seed: {seed}")
                
                tracker, summary = self.run_single_experiment(
                    strategy=strategy,
                    seed=seed,
                    drift_configs=drift_configs
                )
                
                # Save individual run
                run_dir = self.output_dir / strategy / f"seed_{seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                tracker.save(str(run_dir / 'metrics'))
                
                with open(run_dir / 'summary.json', 'w') as f:
                    json.dump(summary, f, indent=2, default=str)
                
                # Aggregate
                baseline_updates = summary.get('communication_metrics', {}).get('baseline_updates', 0)
                aggregators[strategy].add_run(tracker, seed, baseline_updates)
                all_results.append(summary)
        
        # Save aggregated results
        results_df = pd.DataFrame(all_results)
        results_df.to_csv(self.output_dir / 'all_results.csv', index=False)
        
        # Save aggregated summaries
        for strategy, agg in aggregators.items():
            summary_df = agg.get_summary_with_ci()
            summary_df.to_csv(self.output_dir / f'{strategy}_summary.csv', index=False)
        
        print(f"\nResults saved to {self.output_dir}")
        
        return results_df


def run_global_drift_experiment():
    """Run the global drift experiment"""
    from core import get_global_drift_config
    
    config = get_global_drift_config()
    config.seeds = [42, 123, 456]  # Fewer seeds for faster run
    
    runner = ExperimentRunner(config)
    results = runner.run_comparison(
        strategies=['FedAlert', 'FedAvg', 'FLAME', 'LossOnly']
    )
    
    return results


def run_staggered_drift_experiment():
    """Run the staggered drift experiment"""
    from core import get_staggered_drift_config
    
    config = get_staggered_drift_config()
    config.seeds = [42, 123, 456]
    
    runner = ExperimentRunner(config)
    results = runner.run_comparison(
        strategies=['FedAlert', 'FedAvg', 'FedDrift']
    )
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='FedAlert Experiments')
    parser.add_argument('--experiment', type=str, default='global_drift',
                       choices=['global_drift', 'staggered_drift', 'real_drift', 'ablation', 'all'])
    parser.add_argument('--output', type=str, default='./results')
    args = parser.parse_args()
    
    if args.experiment == 'global_drift':
        run_global_drift_experiment()
    elif args.experiment == 'staggered_drift':
        run_staggered_drift_experiment()
    elif args.experiment == 'real_drift':
        from core import get_real_drift_config
        config = get_real_drift_config()
        config.seeds = [42, 123, 456]
        runner = ExperimentRunner(config)
        runner.run_comparison(strategies=['FedAlert', 'FedAvg', 'FLAME', 'LossOnly'])
    elif args.experiment == 'all':
        run_global_drift_experiment()
        run_staggered_drift_experiment()
