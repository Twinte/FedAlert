"""
FedAlert Baselines
Implementation of baseline methods for comparison
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple, Set
from collections import deque
from scipy import stats
import copy

from .models import average_models, trimmed_mean_models


# =============================================================================
# FedAvg - Standard Baseline
# =============================================================================

class FedAvgClient:
    """Standard FedAvg Client - trains every round"""
    
    def __init__(self,
                 client_id: int,
                 model: nn.Module,
                 device: torch.device,
                 local_epochs: int = 1,
                 learning_rate: float = 0.01):
        self.id = client_id
        self.model = model.to(device)
        self.device = device
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
    
    def train(self, data_loader) -> dict:
        """Train locally and return model state"""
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
        self.model.load_state_dict(state_dict)


class FedAvgServer:
    """Standard FedAvg Server"""
    
    def __init__(self, global_model: nn.Module, device: torch.device):
        self.global_model = global_model.to(device)
        self.device = device
    
    def aggregate(self, client_updates: List[dict], weights: Optional[List[float]] = None):
        if not client_updates:
            return
        avg_state = average_models(client_updates, weights)
        self.global_model.load_state_dict(avg_state)
    
    def get_global_model_state(self) -> dict:
        return self.global_model.state_dict()


# =============================================================================
# FLAME - Adaptive Monitoring with KS-Test (Mavromatis et al., 2024)
# =============================================================================

class FLAMEClient:
    """
    FLAME Client - Uses KS-test with adaptive threshold for drift detection
    
    Reference: Mavromatis et al., "FLAME: Adaptive and Reactive Concept Drift 
               Mitigation for Federated Learning Deployments" (2024)
    """
    
    def __init__(self,
                 client_id: int,
                 model: nn.Module,
                 device: torch.device,
                 local_epochs: int = 1,
                 learning_rate: float = 0.01,
                 window_size: int = 20,
                 ks_threshold: float = 0.1,
                 adaptive_factor: float = 0.1):
        self.id = client_id
        self.model = model.to(device)
        self.device = device
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        
        # KS-test parameters
        self.window_size = window_size
        self.ks_threshold = ks_threshold
        self.adaptive_factor = adaptive_factor
        
        # History for KS-test
        self.loss_history: deque = deque(maxlen=window_size)
        self.ks_history: deque = deque(maxlen=window_size)
    
    def detect_drift(self, data_loader) -> Tuple[bool, float]:
        """
        Detect drift using KS-test on loss distribution
        
        Returns:
            (drift_detected, ks_statistic)
        """
        self.model.eval()
        current_losses = []
        
        with torch.no_grad():
            for x, y in data_loader:
                x, y = x.to(self.device), y.to(self.device)
                output = self.model(x)
                losses = F.cross_entropy(output, y, reduction='none')
                current_losses.extend(losses.cpu().numpy())
        
        if len(self.loss_history) < self.window_size // 2:
            # Not enough history yet
            self.loss_history.extend(current_losses[:5])  # Add subset
            return False, 0.0
        
        # Perform KS-test
        historical_losses = list(self.loss_history)
        ks_stat, p_value = stats.ks_2samp(historical_losses, current_losses)
        
        # Adaptive threshold update
        self.ks_history.append(ks_stat)
        if len(self.ks_history) > 5:
            mean_ks = np.mean(list(self.ks_history))
            std_ks = np.std(list(self.ks_history)) + 1e-6
            # Adapt threshold based on recent KS statistics
            self.ks_threshold = (1 - self.adaptive_factor) * self.ks_threshold + \
                               self.adaptive_factor * (mean_ks + 2 * std_ks)
        
        # Update history
        self.loss_history.extend(current_losses[:5])
        
        drift_detected = ks_stat > self.ks_threshold
        return drift_detected, ks_stat
    
    def train(self, data_loader) -> dict:
        """Train locally"""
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
        self.model.load_state_dict(state_dict)


class FLAMEServer:
    """
    FLAME Server - Aggregates with drift-aware weighting
    """
    
    def __init__(self, 
                 global_model: nn.Module, 
                 device: torch.device,
                 drift_threshold: float = 0.3):
        self.global_model = global_model.to(device)
        self.device = device
        self.drift_threshold = drift_threshold
        self.drift_clients: Set[int] = set()
    
    def aggregate_with_drift_info(self, 
                                  client_updates: List[dict],
                                  client_ids: List[int],
                                  drift_detected: Dict[int, bool]):
        """Aggregate with reduced weight for drifting clients"""
        if not client_updates:
            return
        
        # Compute weights (lower for drifting clients)
        weights = []
        for cid in client_ids:
            if drift_detected.get(cid, False):
                weights.append(0.5)  # Reduced weight
                self.drift_clients.add(cid)
            else:
                weights.append(1.0)
        
        # Normalize
        total = sum(weights)
        weights = [w / total for w in weights]
        
        avg_state = average_models(client_updates, weights)
        self.global_model.load_state_dict(avg_state)
    
    def aggregate(self, client_updates: List[dict]):
        """Standard aggregation"""
        if not client_updates:
            return
        avg_state = average_models(client_updates)
        self.global_model.load_state_dict(avg_state)
    
    def get_global_model_state(self) -> dict:
        return self.global_model.state_dict()


# =============================================================================
# FedDrift - Multi-Model Clustering (Jothimurugesan et al., 2023)
# =============================================================================

class FedDriftClient:
    """
    FedDrift Client - Selects best cluster model based on loss
    
    Reference: Jothimurugesan et al., "Federated Learning under Distributed 
               Concept Drift" (AISTATS 2023)
    """
    
    def __init__(self,
                 client_id: int,
                 device: torch.device,
                 local_epochs: int = 1,
                 learning_rate: float = 0.01):
        self.id = client_id
        self.device = device
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.current_cluster = 0
        self.models: List[nn.Module] = []
    
    def set_cluster_models(self, models: List[nn.Module]):
        """Set available cluster models"""
        self.models = [m.to(self.device) for m in models]
    
    def select_cluster(self, data_loader) -> int:
        """Select best cluster based on validation loss"""
        if not self.models:
            return 0
        
        best_loss = float('inf')
        best_cluster = 0
        
        # Get one batch for evaluation
        try:
            x, y = next(iter(data_loader))
            x, y = x.to(self.device), y.to(self.device)
        except StopIteration:
            return 0
        
        with torch.no_grad():
            for i, model in enumerate(self.models):
                model.eval()
                output = model(x)
                loss = F.cross_entropy(output, y).item()
                if loss < best_loss:
                    best_loss = loss
                    best_cluster = i
        
        self.current_cluster = best_cluster
        return best_cluster
    
    def train_selected_cluster(self, data_loader) -> Tuple[int, dict]:
        """Train the selected cluster model"""
        if not self.models:
            raise ValueError("No cluster models set")
        
        model = self.models[self.current_cluster]
        model.train()
        
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=self.learning_rate
        )
        
        for _ in range(self.local_epochs):
            for x, y in data_loader:
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                output = model(x)
                loss = F.cross_entropy(output, y)
                loss.backward()
                optimizer.step()
        
        return self.current_cluster, model.state_dict()


class FedDriftServer:
    """
    FedDrift Server - Manages multiple cluster models
    """
    
    def __init__(self,
                 initial_model: nn.Module,
                 device: torch.device,
                 num_clusters: int = 2):
        self.device = device
        self.num_clusters = num_clusters
        
        # Initialize cluster models
        self.cluster_models: List[nn.Module] = []
        for i in range(num_clusters):
            model = copy.deepcopy(initial_model).to(device)
            # Add small perturbation to make them different
            if i > 0:
                with torch.no_grad():
                    for p in model.parameters():
                        p.add_(torch.randn_like(p) * 0.01)
            self.cluster_models.append(model)
        
        # Track cluster membership
        self.cluster_membership: Dict[int, int] = {}
    
    def get_cluster_models(self) -> List[nn.Module]:
        """Return all cluster models"""
        return self.cluster_models
    
    def aggregate_cluster(self, 
                         cluster_id: int,
                         client_updates: List[dict]):
        """Aggregate updates for a specific cluster"""
        if not client_updates:
            return
        
        avg_state = average_models(client_updates)
        self.cluster_models[cluster_id].load_state_dict(avg_state)
    
    def aggregate_all_clusters(self, 
                              updates_by_cluster: Dict[int, List[dict]]):
        """Aggregate updates for all clusters"""
        for cluster_id, updates in updates_by_cluster.items():
            if updates and cluster_id < self.num_clusters:
                self.aggregate_cluster(cluster_id, updates)
    
    def evaluate_client_on_clusters(self, 
                                    data_loader,
                                    client_id: int) -> int:
        """Evaluate which cluster is best for a client"""
        best_loss = float('inf')
        best_cluster = 0
        
        try:
            x, y = next(iter(data_loader))
            x, y = x.to(self.device), y.to(self.device)
        except StopIteration:
            return 0
        
        with torch.no_grad():
            for i, model in enumerate(self.cluster_models):
                model.eval()
                output = model(x)
                loss = F.cross_entropy(output, y).item()
                if loss < best_loss:
                    best_loss = loss
                    best_cluster = i
        
        self.cluster_membership[client_id] = best_cluster
        return best_cluster


# =============================================================================
# Event-Triggered FL (Weight Divergence Based)
# =============================================================================

class ETFLClient:
    """
    Event-Triggered FL Client
    
    Only sends updates when weight change exceeds threshold.
    """
    
    def __init__(self,
                 client_id: int,
                 model: nn.Module,
                 device: torch.device,
                 local_epochs: int = 1,
                 learning_rate: float = 0.01,
                 divergence_threshold: float = 0.5):
        self.id = client_id
        self.model = model.to(device)
        self.device = device
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.divergence_threshold = divergence_threshold
        
        # Store last broadcast weights
        self.last_broadcast = copy.deepcopy(model.state_dict())
    
    def train_and_check_trigger(self, data_loader) -> Tuple[bool, Optional[dict]]:
        """
        Train locally and check if should send update
        
        Returns:
            (should_send, state_dict or None)
        """
        # Train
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
        
        # Check divergence from last broadcast
        current_state = self.model.state_dict()
        divergence = 0.0
        
        for key in current_state:
            diff = current_state[key].float() - self.last_broadcast[key].float().to(self.device)
            divergence += diff.pow(2).sum().item()
        
        divergence = divergence ** 0.5
        
        should_send = divergence > self.divergence_threshold
        
        if should_send:
            self.last_broadcast = copy.deepcopy(current_state)
            return True, current_state
        
        return False, None
    
    def load_global_model(self, state_dict: dict):
        self.model.load_state_dict(state_dict)
        self.last_broadcast = copy.deepcopy(state_dict)


# =============================================================================
# Loss-Only Detector (Simplified Baseline)
# =============================================================================

class LossOnlyClient:
    """
    Simple loss-based drift detector (no gradient monitoring)
    
    Uses z-score on loss for detection.
    """
    
    def __init__(self,
                 client_id: int,
                 model: nn.Module,
                 device: torch.device,
                 local_epochs: int = 1,
                 learning_rate: float = 0.01,
                 zscore_threshold: float = 2.5):
        self.id = client_id
        self.model = model.to(device)
        self.device = device
        self.local_epochs = local_epochs
        self.learning_rate = learning_rate
        self.zscore_threshold = zscore_threshold
        
        # Baseline
        self.loss_mean = 0.0
        self.loss_std = 1.0
        self.calibrated = False
        
        # History
        self.loss_history: deque = deque(maxlen=50)
    
    def calibrate(self, data_loader, n_batches: int = 10):
        """Calibrate baseline loss statistics"""
        self.model.eval()
        losses = []
        
        with torch.no_grad():
            for i, (x, y) in enumerate(data_loader):
                if i >= n_batches:
                    break
                x, y = x.to(self.device), y.to(self.device)
                output = self.model(x)
                loss = F.cross_entropy(output, y).item()
                losses.append(loss)
        
        if losses:
            self.loss_mean = np.mean(losses)
            self.loss_std = np.std(losses) + 1e-6
            self.calibrated = True
    
    def detect_drift(self, data_loader) -> Tuple[bool, float]:
        """Detect drift using loss z-score"""
        if not self.calibrated:
            return False, 0.0
        
        self.model.eval()
        
        try:
            x, y = next(iter(data_loader))
            x, y = x.to(self.device), y.to(self.device)
        except StopIteration:
            return False, 0.0
        
        with torch.no_grad():
            output = self.model(x)
            current_loss = F.cross_entropy(output, y).item()
        
        self.loss_history.append(current_loss)
        
        zscore = (current_loss - self.loss_mean) / self.loss_std
        drift_detected = abs(zscore) > self.zscore_threshold
        
        return drift_detected, zscore
    
    def train(self, data_loader) -> dict:
        """Train locally"""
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
        self.model.load_state_dict(state_dict)


# =============================================================================
# Factory Functions
# =============================================================================

def create_baseline_system(strategy: str,
                          global_model: nn.Module,
                          num_clients: int,
                          device: torch.device,
                          **kwargs):
    """
    Factory function to create baseline systems
    
    Args:
        strategy: 'FedAvg', 'FLAME', 'FedDrift', 'ETFL', 'LossOnly'
        global_model: Initial model
        num_clients: Number of clients
        device: Torch device
        **kwargs: Strategy-specific parameters
    
    Returns:
        (server, clients_dict)
    """
    if strategy == 'FedAvg':
        server = FedAvgServer(copy.deepcopy(global_model), device)
        clients = {
            i: FedAvgClient(i, copy.deepcopy(global_model), device,
                           local_epochs=kwargs.get('local_epochs', 1),
                           learning_rate=kwargs.get('learning_rate', 0.01))
            for i in range(num_clients)
        }
        return server, clients
    
    elif strategy == 'FLAME':
        server = FLAMEServer(copy.deepcopy(global_model), device)
        clients = {
            i: FLAMEClient(i, copy.deepcopy(global_model), device,
                          local_epochs=kwargs.get('local_epochs', 1),
                          learning_rate=kwargs.get('learning_rate', 0.01),
                          ks_threshold=kwargs.get('ks_threshold', 0.1))
            for i in range(num_clients)
        }
        return server, clients
    
    elif strategy == 'FedDrift':
        num_clusters = kwargs.get('num_clusters', 2)
        server = FedDriftServer(
            copy.deepcopy(global_model), 
            device, 
            num_clusters=num_clusters
        )
        clients = {
            i: FedDriftClient(i, device,
                             local_epochs=kwargs.get('local_epochs', 1),
                             learning_rate=kwargs.get('learning_rate', 0.01))
            for i in range(num_clients)
        }
        # Initialize clients with cluster models
        for client in clients.values():
            client.set_cluster_models(server.get_cluster_models())
        
        return server, clients
    
    elif strategy == 'ETFL':
        server = FedAvgServer(copy.deepcopy(global_model), device)
        clients = {
            i: ETFLClient(i, copy.deepcopy(global_model), device,
                         local_epochs=kwargs.get('local_epochs', 1),
                         learning_rate=kwargs.get('learning_rate', 0.01),
                         divergence_threshold=kwargs.get('divergence_threshold', 0.5))
            for i in range(num_clients)
        }
        return server, clients
    
    elif strategy == 'LossOnly':
        server = FedAvgServer(copy.deepcopy(global_model), device)
        clients = {
            i: LossOnlyClient(i, copy.deepcopy(global_model), device,
                             local_epochs=kwargs.get('local_epochs', 1),
                             learning_rate=kwargs.get('learning_rate', 0.01),
                             zscore_threshold=kwargs.get('zscore_threshold', 2.5))
            for i in range(num_clients)
        }
        return server, clients
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
