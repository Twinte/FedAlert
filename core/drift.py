"""
FedAlert Drift Injection
Comprehensive drift injection for FL experiments
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from torch.utils.data import DataLoader, TensorDataset
from enum import Enum
from dataclasses import dataclass


class DriftType(Enum):
    """Types of concept drift"""
    NONE = "none"
    VIRTUAL = "virtual"      # P(x) changes
    REAL = "real"            # P(y|x) changes  
    LABEL = "label"          # P(y) changes
    GRADUAL = "gradual"      # Slow transition
    RECURRING = "recurring"  # Periodic


@dataclass
class DriftState:
    """Track drift state for a client"""
    is_drifted: bool = False
    drift_type: Optional[DriftType] = None
    drift_round: Optional[int] = None
    drift_magnitude: float = 0.0
    current_progress: float = 0.0  # For gradual drift [0, 1]


class DriftInjector:
    """
    Inject various types of concept drift into client data
    
    Supports:
    - Virtual drift: Changes in P(x) - rotation, noise, blur
    - Real drift: Changes in P(y|x) - label permutation
    - Label drift: Changes in P(y) - class distribution shift
    - Gradual drift: Slow transition over multiple rounds
    - Recurring drift: Periodic drift patterns
    """
    
    def __init__(self, num_classes: int = 10, seed: int = 42):
        self.num_classes = num_classes
        self.rng = np.random.RandomState(seed)
        
        # Track drift state per client
        self.client_drift_states: Dict[int, DriftState] = {}
        
        # For label drift - target distributions
        self.target_distributions: Dict[int, np.ndarray] = {}
        
        # For real drift - label permutations
        self.label_permutations: Dict[int, torch.Tensor] = {}
    
    def get_drifted_clients(self) -> Set[int]:
        """Return set of currently drifted client IDs"""
        return {cid for cid, state in self.client_drift_states.items() 
                if state.is_drifted}
    
    # =========================================================================
    # Virtual Drift: P(x) changes
    # =========================================================================
    
    def apply_virtual_drift(self, 
                           X: torch.Tensor, 
                           magnitude: float = 0.8,
                           transform_type: str = 'rotation') -> torch.Tensor:
        """
        Apply virtual drift by transforming input features
        
        Args:
            X: Input tensor (N, C, H, W)
            magnitude: Probability/strength of transformation
            transform_type: 'rotation', 'noise', 'blur', 'flip'
        
        Returns:
            Transformed tensor
        """
        if transform_type == 'rotation':
            # Rotate by 90, 180, or 270 degrees
            k = self.rng.choice([1, 2, 3])
            X = torch.rot90(X, k=k, dims=[2, 3])
            
        elif transform_type == 'noise':
            # Add Gaussian noise
            noise = torch.randn_like(X) * magnitude * 0.5
            X = torch.clamp(X + noise, -1, 1)  # Assuming normalized [-1, 1]
            
        elif transform_type == 'blur':
            # Simple box blur (average pooling + upsampling)
            if X.shape[2] >= 4:  # Need minimum size
                kernel_size = max(3, int(magnitude * 5))
                if kernel_size % 2 == 0:
                    kernel_size += 1
                padding = kernel_size // 2
                X = torch.nn.functional.avg_pool2d(
                    X, kernel_size=kernel_size, stride=1, padding=padding
                )
                
        elif transform_type == 'flip':
            # Horizontal flip
            X = torch.flip(X, dims=[3])
            
        elif transform_type == 'brightness':
            # Adjust brightness
            factor = 1.0 + (self.rng.random() - 0.5) * magnitude
            X = torch.clamp(X * factor, -1, 1)
            
        elif transform_type == 'combined':
            # Apply multiple transformations
            if self.rng.random() < magnitude:
                X = torch.rot90(X, k=self.rng.choice([1, 2, 3]), dims=[2, 3])
            if self.rng.random() < magnitude * 0.5:
                noise = torch.randn_like(X) * 0.2
                X = torch.clamp(X + noise, -1, 1)
        
        return X
    
    # =========================================================================
    # Real Drift: P(y|x) changes
    # =========================================================================
    
    def apply_real_drift(self,
                        Y: torch.Tensor,
                        client_id: int,
                        magnitude: float = 0.8) -> torch.Tensor:
        """
        Apply real drift by permuting labels
        
        This changes the relationship between features and labels,
        simulating scenarios where the concept itself changes.
        
        Args:
            Y: Label tensor
            client_id: Client identifier (for consistent permutation)
            magnitude: Fraction of labels to permute
        
        Returns:
            Permuted labels
        """
        # Generate or retrieve permutation for this client
        if client_id not in self.label_permutations:
            perm = torch.randperm(self.num_classes)
            self.label_permutations[client_id] = perm
        
        perm = self.label_permutations[client_id]
        
        # Apply permutation with probability = magnitude
        mask = torch.rand(Y.shape) < magnitude
        Y_new = Y.clone()
        Y_new[mask] = perm[Y[mask]]
        
        return Y_new
    
    def apply_partial_label_swap(self,
                                 Y: torch.Tensor,
                                 swap_pairs: List[Tuple[int, int]],
                                 magnitude: float = 0.8) -> torch.Tensor:
        """
        Swap specific label pairs (more controlled real drift)
        
        Args:
            Y: Label tensor
            swap_pairs: List of (label_a, label_b) pairs to swap
            magnitude: Probability of applying swap
        
        Returns:
            Modified labels
        """
        Y_new = Y.clone()
        
        for label_a, label_b in swap_pairs:
            if self.rng.random() < magnitude:
                mask_a = Y == label_a
                mask_b = Y == label_b
                Y_new[mask_a] = label_b
                Y_new[mask_b] = label_a
        
        return Y_new
    
    # =========================================================================
    # Label Drift: P(y) changes
    # =========================================================================
    
    def apply_label_drift(self,
                         X: torch.Tensor,
                         Y: torch.Tensor,
                         target_distribution: np.ndarray,
                         magnitude: float = 0.8) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply label drift by resampling to match target distribution
        
        Args:
            X: Input tensor
            Y: Label tensor
            target_distribution: Target class distribution (sums to 1)
            magnitude: How much to shift toward target (0=no change, 1=full shift)
        
        Returns:
            Resampled (X, Y)
        """
        # Current distribution
        current_dist = torch.zeros(self.num_classes)
        for c in range(self.num_classes):
            current_dist[c] = (Y == c).float().mean()
        
        # Interpolate between current and target
        target_dist = torch.tensor(target_distribution, dtype=torch.float32)
        blended_dist = (1 - magnitude) * current_dist + magnitude * target_dist
        blended_dist = blended_dist / blended_dist.sum()  # Normalize
        
        # Resample
        n_samples = len(Y)
        new_indices = []
        
        for c in range(self.num_classes):
            class_indices = (Y == c).nonzero(as_tuple=True)[0]
            n_from_class = int(n_samples * blended_dist[c].item())
            
            if len(class_indices) > 0 and n_from_class > 0:
                # Sample with replacement if needed
                sampled = class_indices[
                    torch.randint(len(class_indices), (n_from_class,))
                ]
                new_indices.append(sampled)
        
        if new_indices:
            all_indices = torch.cat(new_indices)
            # Shuffle
            all_indices = all_indices[torch.randperm(len(all_indices))]
            return X[all_indices], Y[all_indices]
        
        return X, Y
    
    def generate_dirichlet_distribution(self, alpha: float = 0.5) -> np.ndarray:
        """Generate a random class distribution using Dirichlet"""
        return self.rng.dirichlet([alpha] * self.num_classes)
    
    # =========================================================================
    # Gradual Drift
    # =========================================================================
    
    def apply_gradual_drift(self,
                           X: torch.Tensor,
                           Y: torch.Tensor,
                           client_id: int,
                           current_round: int,
                           drift_start: int,
                           drift_end: int,
                           drift_type: DriftType,
                           final_magnitude: float = 0.8) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply drift that increases gradually over time
        
        Args:
            X, Y: Data tensors
            client_id: Client ID
            current_round: Current training round
            drift_start: Round when drift begins
            drift_end: Round when drift reaches full magnitude
            drift_type: Type of underlying drift (VIRTUAL or REAL)
            final_magnitude: Final drift magnitude
        
        Returns:
            Transformed (X, Y)
        """
        if current_round < drift_start:
            return X, Y
        
        # Compute progress [0, 1]
        progress = min(1.0, (current_round - drift_start) / max(drift_end - drift_start, 1))
        current_magnitude = progress * final_magnitude
        
        # Update state
        if client_id not in self.client_drift_states:
            self.client_drift_states[client_id] = DriftState()
        
        self.client_drift_states[client_id].is_drifted = progress > 0
        self.client_drift_states[client_id].current_progress = progress
        self.client_drift_states[client_id].drift_magnitude = current_magnitude
        
        # Apply appropriate drift type
        if drift_type == DriftType.VIRTUAL:
            X = self.apply_virtual_drift(X, magnitude=current_magnitude)
        elif drift_type == DriftType.REAL:
            Y = self.apply_real_drift(Y, client_id, magnitude=current_magnitude)
        
        return X, Y
    
    # =========================================================================
    # Recurring Drift
    # =========================================================================
    
    def apply_recurring_drift(self,
                             X: torch.Tensor,
                             Y: torch.Tensor,
                             client_id: int,
                             current_round: int,
                             period: int = 50,
                             drift_type: DriftType = DriftType.VIRTUAL,
                             magnitude: float = 0.8) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply drift that recurs periodically
        
        Args:
            period: Number of rounds per cycle (drift, recover, drift, ...)
        
        Returns:
            Transformed (X, Y)
        """
        # Determine if we're in a "drift" phase
        cycle_position = current_round % period
        in_drift_phase = cycle_position < (period // 2)
        
        if in_drift_phase:
            if drift_type == DriftType.VIRTUAL:
                X = self.apply_virtual_drift(X, magnitude=magnitude)
            elif drift_type == DriftType.REAL:
                Y = self.apply_real_drift(Y, client_id, magnitude=magnitude)
        
        # Update state
        if client_id not in self.client_drift_states:
            self.client_drift_states[client_id] = DriftState()
        self.client_drift_states[client_id].is_drifted = in_drift_phase
        
        return X, Y
    
    # =========================================================================
    # High-Level Interface
    # =========================================================================
    
    def inject_drift(self,
                    data_loader: DataLoader,
                    client_id: int,
                    current_round: int,
                    drift_config: 'DriftConfig',
                    batch_size: int = 32) -> DataLoader:
        """
        Main interface to inject drift into a client's data loader
        
        Args:
            data_loader: Original data loader
            client_id: Client ID
            current_round: Current training round
            drift_config: Configuration specifying drift parameters
            batch_size: Batch size for new loader
        
        Returns:
            New DataLoader with drifted data
        """
        # Check if this client should be affected
        if drift_config.affected_clients is not None:
            if client_id not in drift_config.affected_clients:
                return data_loader
        elif hasattr(drift_config, 'affected_fraction'):
            # Use deterministic selection based on client_id
            # If affected_fraction=0.5 and num_clients=50, affect clients 0-24
            total_clients = 100  # Assume max clients (could be passed as param)
            threshold = int(drift_config.affected_fraction * total_clients)
            if client_id >= threshold:
                return data_loader
        
        # Check if we're past the drift round
        if current_round < drift_config.drift_round:
            return data_loader
        
        # Extract all data from loader
        all_X, all_Y = [], []
        for x, y in data_loader:
            all_X.append(x)
            all_Y.append(y)
        
        X = torch.cat(all_X)
        Y = torch.cat(all_Y)
        
        # Apply drift based on type
        drift_type = drift_config.drift_type
        magnitude = drift_config.drift_magnitude
        
        if drift_type == DriftType.VIRTUAL:
            X = self.apply_virtual_drift(X, magnitude=magnitude)
            
        elif drift_type == DriftType.REAL:
            Y = self.apply_real_drift(Y, client_id, magnitude=magnitude)
            
        elif drift_type == DriftType.LABEL:
            if client_id not in self.target_distributions:
                self.target_distributions[client_id] = self.generate_dirichlet_distribution()
            X, Y = self.apply_label_drift(X, Y, self.target_distributions[client_id], magnitude)
            
        elif drift_type == DriftType.GRADUAL:
            drift_end = drift_config.drift_round + drift_config.drift_duration
            X, Y = self.apply_gradual_drift(
                X, Y, client_id, current_round,
                drift_config.drift_round, drift_end,
                DriftType.VIRTUAL, magnitude
            )
            
        elif drift_type == DriftType.RECURRING:
            X, Y = self.apply_recurring_drift(
                X, Y, client_id, current_round,
                drift_config.drift_period, DriftType.VIRTUAL, magnitude
            )
        
        # Update drift state
        if client_id not in self.client_drift_states:
            self.client_drift_states[client_id] = DriftState()
        
        state = self.client_drift_states[client_id]
        state.is_drifted = True
        state.drift_type = drift_type
        state.drift_round = drift_config.drift_round
        state.drift_magnitude = magnitude
        
        # Create new loader
        dataset = TensorDataset(X, Y)
        return DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    def reset_client(self, client_id: int):
        """Reset drift state for a client"""
        if client_id in self.client_drift_states:
            self.client_drift_states[client_id] = DriftState()
        if client_id in self.label_permutations:
            del self.label_permutations[client_id]
        if client_id in self.target_distributions:
            del self.target_distributions[client_id]
    
    def reset_all(self):
        """Reset all drift states"""
        self.client_drift_states.clear()
        self.label_permutations.clear()
        self.target_distributions.clear()


# =============================================================================
# Convenience Functions
# =============================================================================

def create_drift_scenario(scenario: str, num_clients: int = 50) -> List['DriftConfig']:
    """Create predefined drift scenarios"""
    from .config import DriftConfig as DC
    
    if scenario == 'global_virtual':
        return [DC(
            drift_type=DriftType.VIRTUAL,
            drift_round=50,
            drift_magnitude=0.8,
            affected_fraction=1.0
        )]
    
    elif scenario == 'global_real':
        return [DC(
            drift_type=DriftType.REAL,
            drift_round=50,
            drift_magnitude=0.8,
            affected_fraction=1.0
        )]
    
    elif scenario == 'staggered':
        return [
            DC(
                drift_type=DriftType.VIRTUAL,
                drift_round=50,
                drift_magnitude=0.8,
                affected_clients=list(range(num_clients // 2))
            ),
            DC(
                drift_type=DriftType.VIRTUAL,
                drift_round=100,
                drift_magnitude=0.8,
                affected_clients=list(range(num_clients // 2, num_clients))
            )
        ]
    
    elif scenario == 'gradual':
        return [DC(
            drift_type=DriftType.GRADUAL,
            drift_round=50,
            drift_magnitude=0.8,
            drift_duration=30,
            affected_fraction=0.5
        )]
    
    elif scenario == 'mixed':
        # Different clients experience different drift types
        return [
            DC(
                drift_type=DriftType.VIRTUAL,
                drift_round=50,
                drift_magnitude=0.8,
                affected_clients=list(range(0, num_clients // 3))
            ),
            DC(
                drift_type=DriftType.REAL,
                drift_round=50,
                drift_magnitude=0.8,
                affected_clients=list(range(num_clients // 3, 2 * num_clients // 3))
            ),
            DC(
                drift_type=DriftType.LABEL,
                drift_round=50,
                drift_magnitude=0.8,
                affected_clients=list(range(2 * num_clients // 3, num_clients))
            )
        ]
    
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
