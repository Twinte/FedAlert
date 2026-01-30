"""
FedAlert System Implementation
Communication-efficient drift detection for federated learning
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import deque
import copy

from .models import compute_gradient_norm, trimmed_mean_models, average_models


@dataclass
class ClientBaseline:
    """Baseline statistics for a client"""
    loss_mean: float = 0.0
    loss_std: float = 1.0
    grad_mean: float = 0.0
    grad_std: float = 1.0
    n_samples: int = 0
    calibrated: bool = False


@dataclass
class AlertInfo:
    """Information about an alert"""
    triggered: bool = False
    alert_type: str = 'none'  # 'zscore', 'cusum', 'both', 'none'
    grad_zscore: float = 0.0
    cusum_value: float = 0.0
    current_loss: float = 0.0
    current_grad_norm: float = 0.0


class FedAlertClient:
    """
    FedAlert Client Implementation
    
    Implements dual-mode drift detection:
    1. Gradient norm z-score for sudden drift
    2. CUSUM on loss for gradual drift
    """
    
    def __init__(self,
                 client_id: int,
                 model: nn.Module,
                 device: torch.device,
                 zscore_threshold: float = 1.8,
                 cusum_drift_mag: float = 0.05,
                 cusum_threshold: float = 5.0,
                 local_epochs: int = 1,
                 learning_rate: float = 0.01):
        """
        Args:
            client_id: Unique client identifier
            model: Local model
            device: Torch device
            zscore_threshold: Threshold for gradient z-score alert
            cusum_drift_mag: CUSUM drift magnitude parameter (δ)
            cusum_threshold: CUSUM threshold parameter (h)
            local_epochs: Number of local training epochs
            learning_rate: Learning rate for local SGD
        """
        self.id = client_id
        self.model = model.to(device)
        self.device = device
        
        # Detection hyperparameters
        self.zscore_threshold = zscore_threshold
        self.cusum_drift_mag = cusum_drift_mag
        self.cusum_threshold = cusum_threshold
        
        # Training hyperparameters
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        
        # Baseline statistics
        self.baseline = ClientBaseline()
        
        # CUSUM state
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0
        
        # History for debugging/analysis
        self.alert_history: List[AlertInfo] = []
        self.loss_history: deque = deque(maxlen=50)
        self.grad_history: deque = deque(maxlen=50)
    
    def calibrate(self, data_loader, n_batches: int = 10):
        """
        Calibrate baseline statistics from stable data
        
        Should be called during warmup phase when no drift is present.
        """
        self.model.eval()
        losses = []
        grad_norms = []
        
        for i, (x, y) in enumerate(data_loader):
            if i >= n_batches:
                break
                
            x, y = x.to(self.device), y.to(self.device)
            
            # Compute loss
            with torch.no_grad():
                output = self.model(x)
                loss = F.cross_entropy(output, y).item()
                losses.append(loss)
            
            # Compute gradient norm (requires grad)
            self.model.zero_grad()
            output = self.model(x)
            loss_tensor = F.cross_entropy(output, y)
            loss_tensor.backward()
            
            grad_norm = compute_gradient_norm(self.model)
            grad_norms.append(grad_norm)
        
        # Update baseline
        if losses:
            self.baseline.loss_mean = np.mean(losses)
            self.baseline.loss_std = np.std(losses) + 1e-6
        
        if grad_norms:
            self.baseline.grad_mean = np.mean(grad_norms)
            self.baseline.grad_std = np.std(grad_norms) + 1e-6
        
        self.baseline.n_samples = len(losses)
        self.baseline.calibrated = True
        
        # Reset CUSUM
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0
    
    def recalibrate(self, data_loader):
        """
        Recalibrate after drift mitigation
        
        Resets baselines to current "new normal" state.
        """
        self.calibrate(data_loader, n_batches=5)
    
    def set_baseline(self, baseline: ClientBaseline):
        """Set baseline from external source"""
        self.baseline = baseline
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0
    
    def _compute_signals(self, data_loader) -> Tuple[float, float]:
        """
        Compute detection signals (loss and gradient norm)
        
        Returns:
            (current_loss, current_grad_norm)
        """
        self.model.eval()
        
        # Get one batch
        try:
            x, y = next(iter(data_loader))
        except StopIteration:
            return 0.0, 0.0
        
        x, y = x.to(self.device), y.to(self.device)
        
        # Forward pass for loss
        self.model.zero_grad()
        output = self.model(x)
        loss = F.cross_entropy(output, y)
        
        # Backward pass for gradient
        loss.backward()
        grad_norm = compute_gradient_norm(self.model)
        
        return loss.item(), grad_norm
    
    def detect_anomaly(self, data_loader) -> AlertInfo:
        """
        Stage 1: Client-side anomaly detection
        
        Dual-detector approach:
        1. Z-score on gradient norm (instant sudden drift detection)
        2. CUSUM on loss (gradual drift detection)
        
        Returns:
            AlertInfo with detection details
        """
        if not self.baseline.calibrated:
            return AlertInfo(triggered=False, alert_type='not_calibrated')
        
        # Compute current signals
        current_loss, current_grad_norm = self._compute_signals(data_loader)
        
        # Store history
        self.loss_history.append(current_loss)
        self.grad_history.append(current_grad_norm)
        
        # --- Detector A: Gradient Z-Score (Sudden Drift) ---
        grad_zscore = (current_grad_norm - self.baseline.grad_mean) / self.baseline.grad_std
        alert_sudden = grad_zscore > self.zscore_threshold
        
        # --- Detector B: CUSUM (Gradual Drift) ---
        loss_deviation = current_loss - self.baseline.loss_mean
        
        # Update CUSUM accumulators
        self.cusum_pos = max(0, self.cusum_pos + loss_deviation - self.cusum_drift_mag)
        self.cusum_neg = max(0, self.cusum_neg - loss_deviation - self.cusum_drift_mag)
        
        cusum_value = max(self.cusum_pos, self.cusum_neg)
        alert_gradual = cusum_value > self.cusum_threshold
        
        # --- Combine Alerts ---
        triggered = alert_sudden or alert_gradual
        
        if alert_sudden and alert_gradual:
            alert_type = 'both'
        elif alert_sudden:
            alert_type = 'zscore'
        elif alert_gradual:
            alert_type = 'cusum'
        else:
            alert_type = 'none'
        
        alert_info = AlertInfo(
            triggered=triggered,
            alert_type=alert_type,
            grad_zscore=grad_zscore,
            cusum_value=cusum_value,
            current_loss=current_loss,
            current_grad_norm=current_grad_norm
        )
        
        self.alert_history.append(alert_info)
        
        return alert_info
    
    def get_alert_bit(self, data_loader) -> int:
        """Get 1-bit alert (for communication-efficient protocol)"""
        alert = self.detect_anomaly(data_loader)
        return 1 if alert.triggered else 0
    
    def train_local(self, data_loader) -> dict:
        """
        Standard local training
        
        Returns:
            Model state dict after training
        """
        self.model.train()
        optimizer = torch.optim.SGD(
            self.model.parameters(), 
            lr=self.learning_rate
        )
        
        for _ in range(self.local_epochs):
            for x, y in data_loader:
                x, y = x.to(self.device), y.to(self.device)
                
                optimizer.zero_grad()
                output = self.model(x)
                loss = F.cross_entropy(output, y)
                loss.backward()
                optimizer.step()
        
        return self.model.state_dict()
    
    def load_global_model(self, state_dict: dict):
        """Load global model weights"""
        self.model.load_state_dict(state_dict)
    
    def get_model_state(self) -> dict:
        """Get current model state"""
        return self.model.state_dict()


class FedAlertServer:
    """
    FedAlert Server Implementation
    
    Coordinates drift detection and mitigation:
    1. Aggregates client alerts
    2. Verifies drift via model divergence
    3. Triggers mitigation mode
    4. Performs robust aggregation
    """
    
    def __init__(self,
                 global_model: nn.Module,
                 num_clients: int,
                 device: torch.device,
                 critical_mass: float = 0.10,
                 divergence_threshold: float = 0.002,
                 recovery_duration: int = 15):
        """
        Args:
            global_model: Initial global model
            num_clients: Total number of clients
            device: Torch device
            critical_mass: Fraction of alerts needed to trigger verification
            divergence_threshold: Weight divergence threshold for drift confirmation
            recovery_duration: Rounds of mitigation before recalibration
        """
        self.global_model = global_model.to(device)
        self.num_clients = num_clients
        self.device = device
        
        # Detection parameters
        self.critical_mass = critical_mass
        self.divergence_threshold = divergence_threshold
        self.recovery_duration = recovery_duration
        
        # State
        self.mitigation_mode = False
        self.recovery_timer = 0
        self.drifted_clients: Set[int] = set()
        
        # Cooldown to prevent immediate re-triggering after recalibration
        self.cooldown_timer = 0
        self.cooldown_duration = 10  # Rounds to ignore alerts after recalibration
        
        # History
        self.alert_history: List[Dict] = []
        self.divergence_history: List[float] = []
    
    def aggregate_alerts(self, client_alerts: Dict[int, int]) -> bool:
        """
        Stage 2a: Check if alerts exceed critical mass
        
        Args:
            client_alerts: Mapping from client_id -> alert_bit (0 or 1)
        
        Returns:
            True if critical mass exceeded
        """
        if not client_alerts:
            return False
        
        # During cooldown, ignore alerts
        if self.cooldown_timer > 0:
            self.cooldown_timer -= 1
            return False
        
        active_count = len(client_alerts)
        alert_count = sum(client_alerts.values())
        alert_rate = alert_count / active_count
        
        self.alert_history.append({
            'active_clients': active_count,
            'alert_count': alert_count,
            'alert_rate': alert_rate
        })
        
        return alert_rate >= self.critical_mass
    
    def verify_drift(self, 
                    client_ids: List[int],
                    client_models: Dict[int, nn.Module]) -> Tuple[bool, float]:
        """
        Stage 2b: Verify drift via model divergence analysis
        
        Computes weight divergence between client models and global model.
        
        Args:
            client_ids: IDs of clients to verify
            client_models: Mapping from client_id -> trained model
        
        Returns:
            (is_confirmed, average_divergence)
        """
        divergences = []
        global_params = dict(self.global_model.named_parameters())
        
        for client_id in client_ids:
            if client_id not in client_models:
                continue
            
            client_params = dict(client_models[client_id].named_parameters())
            
            # Compute L2 distance
            total_dist = 0.0
            for name in global_params:
                if name in client_params:
                    diff = global_params[name] - client_params[name].to(self.device)
                    total_dist += diff.pow(2).sum().item()
            
            divergences.append(total_dist ** 0.5)
        
        avg_divergence = np.mean(divergences) if divergences else 0.0
        self.divergence_history.append(avg_divergence)
        
        is_confirmed = avg_divergence > self.divergence_threshold
        
        if is_confirmed:
            self.drifted_clients.update(client_ids)
        
        return is_confirmed, avg_divergence
    
    def enter_mitigation_mode(self):
        """Enter mitigation mode"""
        self.mitigation_mode = True
        self.recovery_timer = self.recovery_duration
    
    def exit_mitigation_mode(self):
        """Exit mitigation mode and start cooldown"""
        self.mitigation_mode = False
        self.drifted_clients.clear()
        self.cooldown_timer = self.cooldown_duration  # Start cooldown
    
    def tick_recovery(self) -> bool:
        """
        Decrement recovery timer
        
        Returns:
            True if mitigation complete (timer reached 0)
        """
        if self.mitigation_mode:
            self.recovery_timer -= 1
            if self.recovery_timer <= 0:
                return True
        return False
    
    def aggregate(self, client_updates: List[dict], weights: Optional[List[float]] = None):
        """
        Standard FedAvg aggregation
        
        Args:
            client_updates: List of client state dicts
            weights: Optional weights (default: equal)
        """
        if not client_updates:
            return
        
        avg_state = average_models(client_updates, weights)
        self.global_model.load_state_dict(avg_state)
    
    def robust_aggregate(self, client_updates: List[dict], trim_ratio: float = 0.1):
        """
        Robust aggregation using trimmed mean
        
        Args:
            client_updates: List of client state dicts
            trim_ratio: Fraction to trim from each end
        """
        if not client_updates:
            return
        
        trimmed_state = trimmed_mean_models(client_updates, trim_ratio)
        self.global_model.load_state_dict(trimmed_state)
    
    def get_global_model_state(self) -> dict:
        """Get global model state dict"""
        return self.global_model.state_dict()
    
    def get_status(self) -> Dict:
        """Get current server status"""
        return {
            'mitigation_mode': self.mitigation_mode,
            'recovery_timer': self.recovery_timer,
            'num_drifted_clients': len(self.drifted_clients),
            'drifted_clients': list(self.drifted_clients)
        }


class FedAlertSystem:
    """
    Complete FedAlert System
    
    Orchestrates the full FedAlert protocol including:
    - Client-side detection
    - Server-side verification
    - State machine management
    - Mitigation and recovery
    """
    
    def __init__(self,
                 global_model: nn.Module,
                 num_clients: int,
                 device: torch.device,
                 config: Optional['FedAlertHyperparams'] = None):
        """
        Args:
            global_model: Initial global model
            num_clients: Number of clients
            device: Torch device
            config: FedAlert hyperparameters
        """
        self.device = device
        self.num_clients = num_clients
        
        # Default config if not provided
        if config is None:
            from .config import FedAlertHyperparams
            config = FedAlertHyperparams()
        
        self.config = config
        
        # Initialize server
        self.server = FedAlertServer(
            global_model=global_model,
            num_clients=num_clients,
            device=device,
            critical_mass=config.critical_mass,
            divergence_threshold=config.divergence_threshold,
            recovery_duration=config.recovery_duration
        )
        
        # Initialize clients
        self.clients: Dict[int, FedAlertClient] = {}
        for i in range(num_clients):
            client_model = copy.deepcopy(global_model)
            self.clients[i] = FedAlertClient(
                client_id=i,
                model=client_model,
                device=device,
                zscore_threshold=config.zscore_threshold,
                cusum_drift_mag=config.cusum_drift_magnitude,
                cusum_threshold=config.cusum_threshold
            )
    
    def calibrate_all_clients(self, client_data: Dict[int, 'DataLoader']):
        """Calibrate baselines for all clients"""
        for client_id, data_loader in client_data.items():
            if client_id in self.clients:
                self.clients[client_id].calibrate(data_loader)
    
    def run_round(self,
                  active_clients: List[int],
                  client_data: Dict[int, 'DataLoader']) -> Dict:
        """
        Run a single round of FedAlert protocol
        
        Args:
            active_clients: List of active client IDs this round
            client_data: Mapping from client_id -> DataLoader
        
        Returns:
            Round results dict
        """
        results = {
            'model_updates_sent': 0,
            'alerts': {},
            'alert_types': {},
            'state': 'monitoring'
        }
        
        # Sync clients with global model
        global_state = self.server.get_global_model_state()
        for cid in active_clients:
            self.clients[cid].load_global_model(global_state)
        
        if self.server.mitigation_mode:
            # --- MITIGATION MODE ---
            results['state'] = 'mitigating'
            
            # Collect updates from active clients
            updates = []
            for cid in active_clients:
                if cid in client_data:
                    update = self.clients[cid].train_local(client_data[cid])
                    updates.append(update)
                    results['model_updates_sent'] += 1
            
            # Robust aggregation
            if updates:
                self.server.robust_aggregate(updates)
            
            # Check if recovery complete
            if self.server.tick_recovery():
                results['state'] = 'recalibrating'
                # Recalibrate all clients
                for cid, data_loader in client_data.items():
                    if cid in self.clients:
                        self.clients[cid].load_global_model(
                            self.server.get_global_model_state()
                        )
                        self.clients[cid].recalibrate(data_loader)
                self.server.exit_mitigation_mode()
        
        else:
            # --- MONITORING MODE ---
            results['state'] = 'monitoring'
            
            # Collect alerts from active clients
            client_alerts = {}
            for cid in active_clients:
                if cid in client_data:
                    alert_info = self.clients[cid].detect_anomaly(client_data[cid])
                    client_alerts[cid] = 1 if alert_info.triggered else 0
                    results['alerts'][cid] = alert_info.triggered
                    results['alert_types'][cid] = alert_info.alert_type
            
            # Check critical mass
            if self.server.aggregate_alerts(client_alerts):
                # Verification phase
                alerted_clients = [c for c, a in client_alerts.items() if a == 1]
                
                # Request updates from subset for verification
                verify_subset = alerted_clients[:min(3, len(alerted_clients))]
                client_models = {}
                
                for cid in verify_subset:
                    self.clients[cid].train_local(client_data[cid])
                    client_models[cid] = self.clients[cid].model
                    results['model_updates_sent'] += 1
                
                # Verify drift
                confirmed, divergence = self.server.verify_drift(
                    verify_subset, client_models
                )
                
                if confirmed:
                    results['state'] = 'drift_detected'
                    self.server.enter_mitigation_mode()
        
        return results
    
    def evaluate(self, test_loader) -> Tuple[float, float]:
        """
        Evaluate global model
        
        Returns:
            (accuracy, loss)
        """
        self.server.global_model.eval()
        correct = 0
        total = 0
        total_loss = 0.0
        
        with torch.no_grad():
            for x, y in test_loader:
                x, y = x.to(self.device), y.to(self.device)
                output = self.server.global_model(x)
                loss = F.cross_entropy(output, y)
                total_loss += loss.item() * y.size(0)
                
                pred = output.argmax(dim=1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        
        accuracy = correct / total if total > 0 else 0.0
        avg_loss = total_loss / total if total > 0 else 0.0
        
        return accuracy, avg_loss
