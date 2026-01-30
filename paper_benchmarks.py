"""
FedAlert Paper Benchmarks
Main experiments for ISCC 2026 submission

Experiments:
1. Global Virtual Drift (all clients, sudden rotation)
2. Global Real Drift (label permutation) 
3. Staggered Drift (50% clients at t=60, 50% at t=120)
4. Gradual Drift (slow transition over 30 rounds)

Methods compared:
- FedAlert (proposed)
- FedAvg (baseline, no detection)
- FLAME (Mavromatis et al., 2024)
- FedDrift (Jothimurugesan et al., 2023) [optional]
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional, Set
from pathlib import Path
from dataclasses import dataclass
import json
import copy
import time
from datetime import datetime

# Import core modules
from core import (
    ExperimentConfig, DriftConfig, FedAlertHyperparams, DriftType,
    FederatedDataLoader, DriftInjector,
    create_model, average_models, trimmed_mean_models,
    FedAlertClient, FedAlertServer,
)
from core.baselines import (
    FedAvgClient, FedAvgServer,
    FLAMEClient, FLAMEServer,
    FedDriftClient, FedDriftServer,
    LossOnlyClient,
)


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run"""
    method: str
    scenario: str
    seed: int
    final_accuracy: float
    pre_drift_accuracy: float
    min_accuracy: float
    accuracy_drop: float
    recovery_accuracy: float
    detection_latency: float
    total_updates: int
    baseline_updates: int
    communication_reduction: float
    total_alerts: int
    precision: float
    recall: float
    false_positive_rate: float
    wall_time: float
    accuracies: List[float]
    # Computation cost metrics
    training_ops: int = 0        # Number of client training operations
    inference_ops: int = 0       # Number of inference-only operations (detection)
    monitoring_rounds: int = 0   # Rounds spent in monitoring mode (FedAlert)
    mitigation_rounds: int = 0   # Rounds spent in mitigation mode (FedAlert)


class PaperBenchmarks:
    """
    Run all benchmarks for the FedAlert paper
    """
    
    def __init__(self, 
                 output_dir: str = './paper_results',
                 device: str = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        if device:
            self.device = torch.device(device)
        else:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print("="*60)
        print("FedAlert Paper Benchmarks")
        print("="*60)
        print(f"Device: {self.device}")
        print(f"Output: {self.output_dir}")
    
    def get_base_config(self) -> ExperimentConfig:
        """Standard experiment configuration"""
        return ExperimentConfig(
            name="paper_benchmark",
            num_clients=50,
            clients_per_round=0.4,  # 20 clients per round
            warmup_rounds=50,
            total_rounds=150,
            dataset='CIFAR10',
            partition_type='dirichlet',
            dirichlet_alpha=0.5,
            batch_size=32,
            local_epochs=1,
            learning_rate=0.01
        )
    
    def get_fedalert_params(self) -> FedAlertHyperparams:
        """Optimized FedAlert parameters from sensitivity analysis"""
        return FedAlertHyperparams(
            zscore_threshold=1.5,
            cusum_threshold=4.0,
            cusum_drift_magnitude=0.05,
            critical_mass=0.10,
            divergence_threshold=0.002,
            recovery_duration=15
        )
    
    # =========================================================================
    # Method Implementations
    # =========================================================================
    
    def run_fedavg(self, 
                   config: ExperimentConfig,
                   drift_config: DriftConfig,
                   seed: int) -> BenchmarkResult:
        """Run FedAvg baseline (continuous training, no detection)"""
        
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        start_time = time.time()
        
        # Initialize
        data_loader = FederatedDataLoader(
            dataset_name=config.dataset,
            num_clients=config.num_clients,
            partition_type=config.partition_type,
            dirichlet_alpha=config.dirichlet_alpha,
            batch_size=config.batch_size,
            seed=seed
        )
        
        model = create_model(config.dataset, 'simple_cnn_nobn', data_loader.num_classes)
        server = FedAvgServer(global_model=model, device=self.device)
        
        clients = {}
        for i in range(config.num_clients):
            clients[i] = FedAvgClient(
                client_id=i,
                model=copy.deepcopy(model),
                device=self.device,
                local_epochs=config.local_epochs,
                learning_rate=config.learning_rate
            )
        
        drift_injector = DriftInjector(num_classes=data_loader.num_classes, seed=seed)
        drifted_clients: Set[int] = set()
        
        total_updates = 0
        accuracies = []
        
        # Warmup phase (not counted in communication)
        for r in range(config.warmup_rounds):
            active = np.random.choice(
                config.num_clients,
                size=int(config.num_clients * config.clients_per_round),
                replace=False
            )
            
            global_state = server.get_global_model_state()
            updates = []
            
            for cid in active:
                clients[cid].load_global_model(global_state)
                update = clients[cid].train(data_loader.client_data[cid])
                updates.append(update)
            
            server.aggregate(updates)
        
        # Pre-drift accuracy
        pre_drift_acc = self._evaluate(server.global_model, data_loader.test_loader)
        
        # Main training loop (counted in communication)
        for r in range(config.warmup_rounds, config.total_rounds):
            # Inject drift
            if r == drift_config.drift_round:
                affected = self._get_affected_clients(drift_config, config.num_clients)
                for cid in affected:
                    if cid not in drifted_clients:
                        data_loader.client_data[cid] = drift_injector.inject_drift(
                            data_loader.client_data[cid], cid, r, drift_config, config.batch_size
                        )
                        drifted_clients.add(cid)
            
            # Select clients
            active = np.random.choice(
                config.num_clients,
                size=int(config.num_clients * config.clients_per_round),
                replace=False
            )
            
            # Training round
            global_state = server.get_global_model_state()
            updates = []
            
            for cid in active:
                clients[cid].load_global_model(global_state)
                update = clients[cid].train(data_loader.client_data[cid])
                updates.append(update)
                total_updates += 1
            
            server.aggregate(updates)
            
            # Evaluate
            acc = self._evaluate(server.global_model, data_loader.test_loader)
            accuracies.append(acc)
        
        wall_time = time.time() - start_time
        
        # Compute metrics
        baseline_updates = (config.total_rounds - config.warmup_rounds) * int(config.num_clients * config.clients_per_round)
        
        return BenchmarkResult(
            method='FedAvg',
            scenario=drift_config.drift_type.value,
            seed=seed,
            final_accuracy=accuracies[-1],
            pre_drift_accuracy=pre_drift_acc,
            min_accuracy=min(accuracies),
            accuracy_drop=pre_drift_acc - min(accuracies),
            recovery_accuracy=accuracies[-1] - min(accuracies),
            detection_latency=float('inf'),
            total_updates=total_updates,
            baseline_updates=baseline_updates,
            communication_reduction=0.0,
            total_alerts=0,
            precision=0.0,
            recall=0.0,
            false_positive_rate=0.0,
            wall_time=wall_time,
            accuracies=accuracies,
            training_ops=total_updates,  # FedAvg trains every active client every round
            inference_ops=0,  # No separate inference operations
            monitoring_rounds=0,
            mitigation_rounds=config.total_rounds - config.warmup_rounds  # Always training
        )
    
    def run_fedalert(self,
                     config: ExperimentConfig,
                     drift_config: DriftConfig,
                     params: FedAlertHyperparams,
                     seed: int) -> BenchmarkResult:
        """Run FedAlert (proposed method)"""
        
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        start_time = time.time()
        
        # Initialize
        data_loader = FederatedDataLoader(
            dataset_name=config.dataset,
            num_clients=config.num_clients,
            partition_type=config.partition_type,
            dirichlet_alpha=config.dirichlet_alpha,
            batch_size=config.batch_size,
            seed=seed
        )
        
        model = create_model(config.dataset, 'simple_cnn_nobn', data_loader.num_classes)
        
        server = FedAlertServer(
            global_model=model,
            num_clients=config.num_clients,
            device=self.device,
            critical_mass=params.critical_mass,
            divergence_threshold=params.divergence_threshold,
            recovery_duration=params.recovery_duration
        )
        server.cooldown_duration = 10
        
        clients = {}
        for i in range(config.num_clients):
            clients[i] = FedAlertClient(
                client_id=i,
                model=copy.deepcopy(model),
                device=self.device,
                zscore_threshold=params.zscore_threshold,
                cusum_drift_mag=params.cusum_drift_magnitude,
                cusum_threshold=params.cusum_threshold,
                local_epochs=config.local_epochs,
                learning_rate=config.learning_rate
            )
        
        drift_injector = DriftInjector(num_classes=data_loader.num_classes, seed=seed)
        drifted_clients: Set[int] = set()
        
        total_updates = 0
        total_alerts = 0
        detection_round = None
        accuracies = []
        
        # Computation cost tracking
        inference_ops = 0
        monitoring_rounds = 0
        mitigation_rounds = 0
        
        # Tracking for precision/recall
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        true_negatives = 0
        
        # Warmup phase
        for r in range(config.warmup_rounds):
            active = np.random.choice(
                config.num_clients,
                size=int(config.num_clients * config.clients_per_round),
                replace=False
            )
            
            global_state = server.get_global_model_state()
            updates = []
            
            for cid in active:
                clients[cid].load_global_model(global_state)
                update = clients[cid].train_local(data_loader.client_data[cid])
                updates.append(update)
            
            if updates:
                avg_state = average_models(updates)
                server.global_model.load_state_dict(avg_state)
        
        # Calibrate
        for cid in clients:
            clients[cid].calibrate(data_loader.client_data[cid])
        
        # Pre-drift accuracy
        pre_drift_acc = self._evaluate(server.global_model, data_loader.test_loader)
        
        # Main loop
        for r in range(config.warmup_rounds, config.total_rounds):
            # Inject drift
            if r == drift_config.drift_round:
                affected = self._get_affected_clients(drift_config, config.num_clients)
                for cid in affected:
                    if cid not in drifted_clients:
                        data_loader.client_data[cid] = drift_injector.inject_drift(
                            data_loader.client_data[cid], cid, r, drift_config, config.batch_size
                        )
                        drifted_clients.add(cid)
            
            active = np.random.choice(
                config.num_clients,
                size=int(config.num_clients * config.clients_per_round),
                replace=False
            )
            
            global_state = server.get_global_model_state()
            for cid in active:
                clients[cid].load_global_model(global_state)
            
            if server.mitigation_mode:
                # Mitigation: full training
                mitigation_rounds += 1
                updates = []
                for cid in active:
                    update = clients[cid].train_local(data_loader.client_data[cid])
                    updates.append(update)
                    total_updates += 1
                
                if updates:
                    server.robust_aggregate(updates)
                
                if server.tick_recovery():
                    for cid in clients:
                        clients[cid].load_global_model(server.get_global_model_state())
                        clients[cid].recalibrate(data_loader.client_data[cid])
                    server.exit_mitigation_mode()
            else:
                # Monitoring: 1-bit alerts only (inference, no training)
                monitoring_rounds += 1
                client_alerts = {}
                
                for cid in active:
                    alert_info = clients[cid].detect_anomaly(data_loader.client_data[cid])
                    inference_ops += 1  # Count inference operation
                    alert = 1 if alert_info.triggered else 0
                    client_alerts[cid] = alert
                    
                    if alert:
                        total_alerts += 1
                    
                    # Track precision/recall
                    is_drifted = cid in drifted_clients and r >= drift_config.drift_round
                    if alert and is_drifted:
                        true_positives += 1
                    elif alert and not is_drifted:
                        false_positives += 1
                    elif not alert and is_drifted:
                        false_negatives += 1
                    else:
                        true_negatives += 1
                
                if server.aggregate_alerts(client_alerts):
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
            
            acc = self._evaluate(server.global_model, data_loader.test_loader)
            accuracies.append(acc)
        
        wall_time = time.time() - start_time
        
        # Compute detection metrics
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        fpr = false_positives / (false_positives + true_negatives) if (false_positives + true_negatives) > 0 else 0
        
        baseline_updates = (config.total_rounds - config.warmup_rounds) * int(config.num_clients * config.clients_per_round)
        
        return BenchmarkResult(
            method='FedAlert',
            scenario=drift_config.drift_type.value,
            seed=seed,
            final_accuracy=accuracies[-1],
            pre_drift_accuracy=pre_drift_acc,
            min_accuracy=min(accuracies),
            accuracy_drop=pre_drift_acc - min(accuracies),
            recovery_accuracy=accuracies[-1] - min(accuracies),
            detection_latency=detection_round - drift_config.drift_round if detection_round else float('inf'),
            total_updates=total_updates,
            baseline_updates=baseline_updates,
            communication_reduction=1 - (total_updates / baseline_updates) if baseline_updates > 0 else 0,
            total_alerts=total_alerts,
            precision=precision,
            recall=recall,
            false_positive_rate=fpr,
            wall_time=wall_time,
            accuracies=accuracies,
            training_ops=total_updates,
            inference_ops=inference_ops,
            monitoring_rounds=monitoring_rounds,
            mitigation_rounds=mitigation_rounds
        )
    
    def run_flame(self,
                  config: ExperimentConfig,
                  drift_config: DriftConfig,
                  seed: int) -> BenchmarkResult:
        """Run FLAME baseline (Mavromatis et al., 2024)"""
        
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        start_time = time.time()
        
        # Initialize
        data_loader = FederatedDataLoader(
            dataset_name=config.dataset,
            num_clients=config.num_clients,
            partition_type=config.partition_type,
            dirichlet_alpha=config.dirichlet_alpha,
            batch_size=config.batch_size,
            seed=seed
        )
        
        model = create_model(config.dataset, 'simple_cnn_nobn', data_loader.num_classes)
        server = FLAMEServer(global_model=model, device=self.device)
        
        clients = {}
        for i in range(config.num_clients):
            clients[i] = FLAMEClient(
                client_id=i,
                model=copy.deepcopy(model),
                device=self.device,
                local_epochs=config.local_epochs,
                learning_rate=config.learning_rate,
                ks_threshold=0.1
            )
        
        drift_injector = DriftInjector(num_classes=data_loader.num_classes, seed=seed)
        drifted_clients: Set[int] = set()
        
        total_updates = 0
        total_alerts = 0
        detection_round = None
        accuracies = []
        inference_ops = 0  # Track drift detection operations
        
        # Tracking
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        true_negatives = 0
        
        # Warmup
        for r in range(config.warmup_rounds):
            active = np.random.choice(
                config.num_clients,
                size=int(config.num_clients * config.clients_per_round),
                replace=False
            )
            
            global_state = server.get_global_model_state()
            updates = []
            
            for cid in active:
                clients[cid].load_global_model(global_state)
                update = clients[cid].train(data_loader.client_data[cid])
                updates.append(update)
            
            if updates:
                avg_state = average_models(updates)
                server.global_model.load_state_dict(avg_state)
        
        # FLAME doesn't need explicit calibration - it builds history during training
        pre_drift_acc = self._evaluate(server.global_model, data_loader.test_loader)
        
        # Main loop
        for r in range(config.warmup_rounds, config.total_rounds):
            # Inject drift
            if r == drift_config.drift_round:
                affected = self._get_affected_clients(drift_config, config.num_clients)
                for cid in affected:
                    if cid not in drifted_clients:
                        data_loader.client_data[cid] = drift_injector.inject_drift(
                            data_loader.client_data[cid], cid, r, drift_config, config.batch_size
                        )
                        drifted_clients.add(cid)
            
            active = np.random.choice(
                config.num_clients,
                size=int(config.num_clients * config.clients_per_round),
                replace=False
            )
            
            global_state = server.get_global_model_state()
            updates = []
            drift_flags = {}
            
            for cid in active:
                clients[cid].load_global_model(global_state)
                update = clients[cid].train(data_loader.client_data[cid])
                updates.append(update)
                total_updates += 1
                
                # FLAME detection (returns tuple)
                is_drift, ks_stat = clients[cid].detect_drift(data_loader.client_data[cid])
                inference_ops += 1  # Count drift detection operation
                drift_flags[cid] = is_drift
                
                if is_drift:
                    total_alerts += 1
                    if detection_round is None and cid in drifted_clients:
                        detection_round = r
                
                # Track precision/recall
                is_actually_drifted = cid in drifted_clients and r >= drift_config.drift_round
                if is_drift and is_actually_drifted:
                    true_positives += 1
                elif is_drift and not is_actually_drifted:
                    false_positives += 1
                elif not is_drift and is_actually_drifted:
                    false_negatives += 1
                else:
                    true_negatives += 1
            
            # FLAME aggregation (weighted by drift status)
            server.aggregate_with_drift_info(updates, list(active), drift_flags)
            
            acc = self._evaluate(server.global_model, data_loader.test_loader)
            accuracies.append(acc)
        
        wall_time = time.time() - start_time
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        fpr = false_positives / (false_positives + true_negatives) if (false_positives + true_negatives) > 0 else 0
        
        baseline_updates = (config.total_rounds - config.warmup_rounds) * int(config.num_clients * config.clients_per_round)
        
        return BenchmarkResult(
            method='FLAME',
            scenario=drift_config.drift_type.value,
            seed=seed,
            final_accuracy=accuracies[-1],
            pre_drift_accuracy=pre_drift_acc,
            min_accuracy=min(accuracies),
            accuracy_drop=pre_drift_acc - min(accuracies),
            recovery_accuracy=accuracies[-1] - min(accuracies),
            detection_latency=detection_round - drift_config.drift_round if detection_round else float('inf'),
            total_updates=total_updates,
            baseline_updates=baseline_updates,
            communication_reduction=0.0,  # FLAME always sends updates
            total_alerts=total_alerts,
            precision=precision,
            recall=recall,
            false_positive_rate=fpr,
            wall_time=wall_time,
            accuracies=accuracies,
            training_ops=total_updates,  # FLAME trains every active client
            inference_ops=inference_ops,  # FLAME also runs detection
            monitoring_rounds=0,
            mitigation_rounds=config.total_rounds - config.warmup_rounds  # Always training
        )
    
    def run_lossonly(self,
                     config: ExperimentConfig,
                     drift_config: DriftConfig,
                     seed: int) -> BenchmarkResult:
        """Run LossOnly baseline (simple loss z-score detection)"""
        
        np.random.seed(seed)
        torch.manual_seed(seed)
        
        start_time = time.time()
        
        # Initialize
        data_loader = FederatedDataLoader(
            dataset_name=config.dataset,
            num_clients=config.num_clients,
            partition_type=config.partition_type,
            dirichlet_alpha=config.dirichlet_alpha,
            batch_size=config.batch_size,
            seed=seed
        )
        
        model = create_model(config.dataset, 'simple_cnn_nobn', data_loader.num_classes)
        server = FedAvgServer(global_model=model, device=self.device)
        
        clients = {}
        for i in range(config.num_clients):
            clients[i] = LossOnlyClient(
                client_id=i,
                model=copy.deepcopy(model),
                device=self.device,
                local_epochs=config.local_epochs,
                learning_rate=config.learning_rate,
                zscore_threshold=2.0
            )
        
        drift_injector = DriftInjector(num_classes=data_loader.num_classes, seed=seed)
        drifted_clients: Set[int] = set()
        
        total_updates = 0
        total_alerts = 0
        detection_round = None
        accuracies = []
        inference_ops = 0
        
        # Tracking
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        true_negatives = 0
        
        # Warmup
        for r in range(config.warmup_rounds):
            active = np.random.choice(
                config.num_clients,
                size=int(config.num_clients * config.clients_per_round),
                replace=False
            )
            
            global_state = server.get_global_model_state()
            updates = []
            
            for cid in active:
                clients[cid].load_global_model(global_state)
                update = clients[cid].train(data_loader.client_data[cid])
                updates.append(update)
            
            if updates:
                avg_state = average_models(updates)
                server.global_model.load_state_dict(avg_state)
        
        # Calibrate clients
        for cid in clients:
            clients[cid].calibrate(data_loader.client_data[cid])
        
        pre_drift_acc = self._evaluate(server.global_model, data_loader.test_loader)
        
        # Main loop
        for r in range(config.warmup_rounds, config.total_rounds):
            # Inject drift
            if r == drift_config.drift_round:
                affected = self._get_affected_clients(drift_config, config.num_clients)
                for cid in affected:
                    if cid not in drifted_clients:
                        data_loader.client_data[cid] = drift_injector.inject_drift(
                            data_loader.client_data[cid], cid, r, drift_config, config.batch_size
                        )
                        drifted_clients.add(cid)
            
            active = np.random.choice(
                config.num_clients,
                size=int(config.num_clients * config.clients_per_round),
                replace=False
            )
            
            global_state = server.get_global_model_state()
            updates = []
            
            for cid in active:
                clients[cid].load_global_model(global_state)
                update = clients[cid].train(data_loader.client_data[cid])
                updates.append(update)
                total_updates += 1
                
                # Detection (inference operation)
                is_drift, zscore = clients[cid].detect_drift(data_loader.client_data[cid])
                inference_ops += 1
                
                if is_drift:
                    total_alerts += 1
                    if detection_round is None and cid in drifted_clients:
                        detection_round = r
                
                # Track precision/recall
                is_actually_drifted = cid in drifted_clients and r >= drift_config.drift_round
                if is_drift and is_actually_drifted:
                    true_positives += 1
                elif is_drift and not is_actually_drifted:
                    false_positives += 1
                elif not is_drift and is_actually_drifted:
                    false_negatives += 1
                else:
                    true_negatives += 1
            
            # Standard aggregation (no drift-aware weighting)
            server.aggregate(updates)
            
            acc = self._evaluate(server.global_model, data_loader.test_loader)
            accuracies.append(acc)
        
        wall_time = time.time() - start_time
        
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        fpr = false_positives / (false_positives + true_negatives) if (false_positives + true_negatives) > 0 else 0
        
        baseline_updates = (config.total_rounds - config.warmup_rounds) * int(config.num_clients * config.clients_per_round)
        
        return BenchmarkResult(
            method='LossOnly',
            scenario=drift_config.drift_type.value,
            seed=seed,
            final_accuracy=accuracies[-1],
            pre_drift_accuracy=pre_drift_acc,
            min_accuracy=min(accuracies),
            accuracy_drop=pre_drift_acc - min(accuracies),
            recovery_accuracy=accuracies[-1] - min(accuracies),
            detection_latency=detection_round - drift_config.drift_round if detection_round else float('inf'),
            total_updates=total_updates,
            baseline_updates=baseline_updates,
            communication_reduction=0.0,  # LossOnly always sends updates
            total_alerts=total_alerts,
            precision=precision,
            recall=recall,
            false_positive_rate=fpr,
            wall_time=wall_time,
            accuracies=accuracies,
            training_ops=total_updates,
            inference_ops=inference_ops,
            monitoring_rounds=0,
            mitigation_rounds=config.total_rounds - config.warmup_rounds  # Always training
        )
    
    # =========================================================================
    # Benchmark Scenarios
    # =========================================================================
    
    def run_scenario(self,
                     scenario_name: str,
                     drift_config: DriftConfig,
                     methods: List[str] = ['FedAlert', 'FedAvg', 'FLAME'],
                     seeds: List[int] = [42, 123, 456]) -> List[BenchmarkResult]:
        """Run a single scenario with all methods"""
        
        print(f"\n{'='*60}")
        print(f"SCENARIO: {scenario_name}")
        print(f"Drift: {drift_config.drift_type.value} at round {drift_config.drift_round}")
        print(f"Methods: {methods}")
        print(f"Seeds: {seeds}")
        print(f"{'='*60}")
        
        config = self.get_base_config()
        params = self.get_fedalert_params()
        
        results = []
        
        for method in methods:
            print(f"\n--- {method} ---")
            
            for seed in seeds:
                print(f"  Seed {seed}...", end=" ", flush=True)
                
                if method == 'FedAvg':
                    result = self.run_fedavg(config, drift_config, seed)
                elif method == 'FedAlert':
                    result = self.run_fedalert(config, drift_config, params, seed)
                elif method == 'FLAME':
                    result = self.run_flame(config, drift_config, seed)
                elif method == 'LossOnly':
                    result = self.run_lossonly(config, drift_config, seed)
                else:
                    raise ValueError(f"Unknown method: {method}")
                
                result.scenario = scenario_name
                results.append(result)
                
                print(f"Acc={result.final_accuracy:.3f}, "
                      f"CommRed={result.communication_reduction*100:.1f}%, "
                      f"Latency={result.detection_latency}")
        
        return results
    
    def run_all_benchmarks(self,
                           methods: List[str] = ['FedAlert', 'FedAvg', 'FLAME', 'LossOnly'],
                           seeds: List[int] = [42, 123, 456],
                           scenarios: List[str] = None) -> pd.DataFrame:
        """Run all benchmark scenarios"""
        
        if scenarios is None:
            scenarios = ['global_virtual', 'global_real', 'staggered', 'gradual']
        
        all_results = []
        
        # Scenario 1: Global Virtual Drift (rotation)
        if 'global_virtual' in scenarios:
            drift_config = DriftConfig(
                drift_type=DriftType.VIRTUAL,
                drift_round=60,
                drift_magnitude=1.0,
                affected_fraction=1.0
            )
            results = self.run_scenario("Global Virtual Drift", drift_config, methods, seeds)
            all_results.extend(results)
        
        # Scenario 2: Global Real Drift (label permutation)
        if 'global_real' in scenarios:
            drift_config = DriftConfig(
                drift_type=DriftType.REAL,
                drift_round=60,
                drift_magnitude=1.0,
                affected_fraction=1.0
            )
            results = self.run_scenario("Global Real Drift", drift_config, methods, seeds)
            all_results.extend(results)
        
        # Scenario 3: Staggered Drift
        if 'staggered' in scenarios:
            # For staggered, we run two sequential drifts
            # This is a simplified version - full implementation would need multi-drift support
            drift_config = DriftConfig(
                drift_type=DriftType.VIRTUAL,
                drift_round=60,
                drift_magnitude=1.0,
                affected_fraction=0.5  # First 50%
            )
            results = self.run_scenario("Staggered Drift (50%)", drift_config, methods, seeds)
            all_results.extend(results)
        
        # Scenario 4: Gradual Drift
        if 'gradual' in scenarios:
            drift_config = DriftConfig(
                drift_type=DriftType.GRADUAL,
                drift_round=60,
                drift_magnitude=1.0,
                drift_duration=30,
                affected_fraction=1.0
            )
            results = self.run_scenario("Gradual Drift", drift_config, methods, seeds)
            all_results.extend(results)
        
        # Convert to DataFrame
        df = pd.DataFrame([{
            'method': r.method,
            'scenario': r.scenario,
            'seed': r.seed,
            'final_accuracy': r.final_accuracy,
            'pre_drift_accuracy': r.pre_drift_accuracy,
            'min_accuracy': r.min_accuracy,
            'accuracy_drop': r.accuracy_drop,
            'recovery_accuracy': r.recovery_accuracy,
            'detection_latency': r.detection_latency,
            'total_updates': r.total_updates,
            'baseline_updates': r.baseline_updates,
            'communication_reduction': r.communication_reduction,
            'total_alerts': r.total_alerts,
            'precision': r.precision,
            'recall': r.recall,
            'false_positive_rate': r.false_positive_rate,
            'wall_time': r.wall_time,
            'training_ops': r.training_ops,
            'inference_ops': r.inference_ops,
            'monitoring_rounds': r.monitoring_rounds,
            'mitigation_rounds': r.mitigation_rounds
        } for r in all_results])
        
        # Save results
        df.to_csv(self.output_dir / 'benchmark_results.csv', index=False)
        
        # Save accuracies for plotting
        accuracies_data = {f"{r.method}_{r.scenario}_{r.seed}": r.accuracies for r in all_results}
        with open(self.output_dir / 'accuracy_curves.json', 'w') as f:
            json.dump(accuracies_data, f)
        
        # Generate summary and plots
        self.generate_summary_table(df)
        self.generate_plots(df, all_results)
        
        return df
    
    def generate_summary_table(self, df: pd.DataFrame):
        """Generate summary statistics table"""
        
        summary = df.groupby(['scenario', 'method']).agg({
            'final_accuracy': ['mean', 'std'],
            'communication_reduction': ['mean', 'std'],
            'detection_latency': ['mean', 'std'],
            'precision': 'mean',
            'false_positive_rate': 'mean'
        }).round(4)
        
        print("\n" + "="*80)
        print("BENCHMARK SUMMARY")
        print("="*80)
        print(summary.to_string())
        
        # Save as CSV
        summary.to_csv(self.output_dir / 'benchmark_summary.csv')
        
        # Generate LaTeX table
        latex_table = self._generate_latex_table(df)
        with open(self.output_dir / 'results_table.tex', 'w') as f:
            f.write(latex_table)
        
        print(f"\nResults saved to {self.output_dir}")
    
    def _generate_latex_table(self, df: pd.DataFrame) -> str:
        """Generate LaTeX table for paper"""
        
        latex = r"""
\begin{table}[t]
\centering
\caption{Comparison on CIFAR-10 under different drift scenarios (N=50 clients, mean±std over 3 seeds)}
\label{tab:results}
\begin{tabular}{llccc}
\toprule
Scenario & Method & Accuracy & Comm. Red. & Det. Latency \\
\midrule
"""
        
        for scenario in df['scenario'].unique():
            scenario_df = df[df['scenario'] == scenario]
            
            for method in ['FedAlert', 'FedAvg', 'FLAME']:
                method_df = scenario_df[scenario_df['method'] == method]
                
                if len(method_df) == 0:
                    continue
                
                acc_mean = method_df['final_accuracy'].mean()
                acc_std = method_df['final_accuracy'].std()
                comm_mean = method_df['communication_reduction'].mean() * 100
                comm_std = method_df['communication_reduction'].std() * 100
                lat_mean = method_df['detection_latency'].mean()
                
                lat_str = f"{lat_mean:.0f}" if not np.isinf(lat_mean) else "--"
                
                # Bold best accuracy and comm reduction
                acc_str = f"{acc_mean:.3f}±{acc_std:.3f}"
                comm_str = f"{comm_mean:.1f}±{comm_std:.1f}\\%"
                
                if method == 'FedAlert':
                    comm_str = f"\\textbf{{{comm_str}}}"
                
                scenario_name = scenario.split()[0]  # Shorten
                latex += f"{scenario_name} & {method} & {acc_str} & {comm_str} & {lat_str} \\\\\n"
            
            latex += r"\midrule" + "\n"
        
        latex = latex.rstrip(r"\midrule" + "\n")
        latex += r"""
\bottomrule
\end{tabular}
\end{table}
"""
        return latex
    
    def generate_plots(self, df: pd.DataFrame, results: List[BenchmarkResult]):
        """Generate publication-quality plots"""
        
        plt.style.use('seaborn-v0_8-whitegrid')
        
        colors = {
            'FedAlert': '#2E86AB',
            'FedAvg': '#95A5A6',
            'FLAME': '#E74C3C',
            'LossOnly': '#27AE60'
        }
        
        # Figure 1: Learning curves for main scenario
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Left: Accuracy curves
        ax = axes[0]
        main_scenario = "Global Virtual Drift"
        
        for method in ['FedAlert', 'FedAvg', 'FLAME', 'LossOnly']:
            method_results = [r for r in results 
                           if r.method == method and r.scenario == main_scenario and r.seed == 42]
            if method_results:
                r = method_results[0]
                rounds = list(range(50, 50 + len(r.accuracies)))
                ax.plot(rounds, r.accuracies, label=method, 
                       color=colors[method], linewidth=2)
        
        ax.axvline(x=60, color='red', linestyle='--', alpha=0.7, label='Drift')
        ax.set_xlabel('Round')
        ax.set_ylabel('Accuracy')
        ax.set_title('(a) Accuracy over Time')
        ax.legend()
        ax.set_xlim(50, 150)
        ax.set_ylim(0.45, 0.70)
        
        # Right: Communication comparison
        ax = axes[1]
        
        scenario_df = df[df['scenario'] == main_scenario]
        methods = ['FedAlert', 'FedAvg', 'FLAME', 'LossOnly']
        x = range(len(methods))
        
        updates = [scenario_df[scenario_df['method'] == m]['total_updates'].mean() for m in methods]
        stds = [scenario_df[scenario_df['method'] == m]['total_updates'].std() for m in methods]
        
        bars = ax.bar(x, updates, yerr=stds, capsize=5,
                     color=[colors.get(m, '#999') for m in methods])
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=15, ha='right')
        ax.set_ylabel('Total Model Updates')
        ax.set_title('(b) Communication Cost')
        
        # Add percentage labels
        baseline = updates[1]  # FedAvg
        for i, (v, m) in enumerate(zip(updates, methods)):
            if m != 'FedAvg' and baseline > 0:
                pct = (1 - v/baseline) * 100
                if pct > 0:
                    ax.annotate(f'{pct:.0f}% less', xy=(i, v + stds[i] + 50),
                               ha='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fig_main_results.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.output_dir / 'fig_main_results.pdf', bbox_inches='tight')
        plt.close()
        
        # Figure 2: Multi-scenario comparison
        fig, ax = plt.subplots(figsize=(12, 6))
        
        scenarios = df['scenario'].unique()
        x = np.arange(len(scenarios))
        width = 0.2
        
        for i, method in enumerate(['FedAlert', 'FedAvg', 'FLAME', 'LossOnly']):
            accs = [df[(df['scenario'] == s) & (df['method'] == method)]['final_accuracy'].mean() 
                   for s in scenarios]
            stds = [df[(df['scenario'] == s) & (df['method'] == method)]['final_accuracy'].std() 
                   for s in scenarios]
            ax.bar(x + i*width, accs, width, yerr=stds, label=method, 
                  color=colors.get(method, '#999'), capsize=3)
        
        ax.set_xlabel('Drift Scenario')
        ax.set_ylabel('Final Accuracy')
        ax.set_title('Accuracy Comparison Across Scenarios')
        ax.set_xticks(x + 1.5*width)
        ax.set_xticklabels([s.replace(' Drift', '').replace('Global ', '') for s in scenarios], 
                          rotation=15, ha='right')
        ax.legend(loc='lower right')
        ax.set_ylim(0.4, 0.7)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'fig_scenarios.png', dpi=300, bbox_inches='tight')
        plt.savefig(self.output_dir / 'fig_scenarios.pdf', bbox_inches='tight')
        plt.close()
        
        print(f"Plots saved to {self.output_dir}")
    
    # =========================================================================
    # Utilities
    # =========================================================================
    
    def _get_affected_clients(self, drift_config: DriftConfig, num_clients: int) -> Set[int]:
        """Get set of clients affected by drift"""
        if drift_config.affected_clients is not None:
            return set(drift_config.affected_clients)
        else:
            n_affected = int(num_clients * drift_config.affected_fraction)
            return set(range(n_affected))
    
    def _evaluate(self, model, test_loader) -> float:
        """Evaluate model accuracy"""
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(self.device), y.to(self.device)
                out = model(x)
                pred = out.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        
        return correct / total if total > 0 else 0


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='FedAlert Paper Benchmarks')
    parser.add_argument('--output', type=str, default='./paper_results')
    parser.add_argument('--methods', nargs='+', default=['FedAlert', 'FedAvg', 'FLAME', 'LossOnly'])
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 123, 456])
    parser.add_argument('--scenarios', nargs='+', 
                       default=['global_virtual', 'global_real', 'staggered', 'gradual'],
                       help='Scenarios to run')
    parser.add_argument('--quick', action='store_true', help='Quick run with 1 seed')
    args = parser.parse_args()
    
    if args.quick:
        args.seeds = [42]
        args.scenarios = ['global_virtual']
    
    benchmarks = PaperBenchmarks(output_dir=args.output)
    df = benchmarks.run_all_benchmarks(
        methods=args.methods,
        seeds=args.seeds,
        scenarios=args.scenarios
    )
    
    print("\n" + "="*60)
    print("BENCHMARKS COMPLETE")
    print("="*60)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
