"""
FedAlert Experiment Configuration
Centralized configuration for reproducible experiments
"""

from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Any
from enum import Enum
import json
from pathlib import Path


class DriftType(Enum):
    """Types of concept drift"""
    NONE = "none"
    VIRTUAL = "virtual"      # P(x) changes (e.g., rotation, noise)
    REAL = "real"            # P(y|x) changes (e.g., label permutation)
    LABEL = "label"          # P(y) changes (e.g., class imbalance shift)
    GRADUAL = "gradual"      # Slow transition
    RECURRING = "recurring"  # Periodic drift


class Strategy(Enum):
    """FL strategies to compare"""
    FEDAVG = "FedAvg"
    FEDALERT = "FedAlert"
    FLAME = "FLAME"
    FEDDRIFT = "FedDrift"
    ETFL = "ETFL"
    LOSS_ONLY = "LossOnly"


@dataclass
class DriftConfig:
    """Configuration for drift injection"""
    drift_type: DriftType = DriftType.VIRTUAL
    drift_round: int = 50
    drift_magnitude: float = 0.8
    affected_clients: Optional[List[int]] = None  # None = use affected_fraction
    affected_fraction: float = 0.5
    drift_duration: int = 1       # For gradual drift
    drift_period: int = 50        # For recurring drift
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['drift_type'] = self.drift_type.value
        return d
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'DriftConfig':
        d['drift_type'] = DriftType(d['drift_type'])
        return cls(**d)


@dataclass
class FedAlertHyperparams:
    """Hyperparameters specific to FedAlert"""
    # Gradient Z-score detector (sudden drift)
    zscore_threshold: float = 1.8
    
    # CUSUM detector (gradual drift)
    cusum_drift_magnitude: float = 0.05
    cusum_threshold: float = 5.0
    
    # Server-side
    critical_mass: float = 0.10
    divergence_threshold: float = 0.002
    
    # Recovery
    recovery_duration: int = 15
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass 
class ExperimentConfig:
    """Master configuration for experiments"""
    # Experiment metadata
    name: str = "default_experiment"
    description: str = ""
    
    # FL setup
    num_clients: int = 50
    clients_per_round: float = 0.4  # Fraction of clients selected each round
    local_epochs: int = 1
    learning_rate: float = 0.01
    batch_size: int = 32
    
    # Training schedule
    warmup_rounds: int = 40
    total_rounds: int = 150
    
    # Dataset
    dataset: str = "CIFAR10"  # CIFAR10, FMNIST, MNIST
    partition_type: str = "dirichlet"  # dirichlet, iid, shard
    dirichlet_alpha: float = 0.5  # Lower = more heterogeneous
    
    # Drift configuration
    drift_configs: List[DriftConfig] = field(default_factory=list)
    
    # FedAlert hyperparameters
    fedalert_params: FedAlertHyperparams = field(default_factory=FedAlertHyperparams)
    
    # Reproducibility
    seeds: List[int] = field(default_factory=lambda: [42, 123, 456, 789, 1011])
    
    # Output
    output_dir: str = "./results"
    save_models: bool = False
    verbose: bool = True
    
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d['drift_configs'] = [dc.to_dict() if hasattr(dc, 'to_dict') else dc 
                              for dc in self.drift_configs]
        d['fedalert_params'] = self.fedalert_params.to_dict()
        return d
    
    def save(self, path: str):
        """Save configuration to JSON"""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'ExperimentConfig':
        """Load configuration from JSON"""
        with open(path, 'r') as f:
            d = json.load(f)
        
        d['drift_configs'] = [DriftConfig.from_dict(dc) for dc in d['drift_configs']]
        d['fedalert_params'] = FedAlertHyperparams(**d['fedalert_params'])
        return cls(**d)


# =============================================================================
# Predefined Experiment Configurations
# =============================================================================

def get_global_drift_config() -> ExperimentConfig:
    """Configuration for global drift experiment (all clients affected)"""
    return ExperimentConfig(
        name="global_drift",
        description="All clients experience sudden virtual drift at round 60",
        num_clients=50,
        warmup_rounds=50,
        total_rounds=200,  # Longer experiment to show savings
        drift_configs=[
            DriftConfig(
                drift_type=DriftType.VIRTUAL,
                drift_round=60,  # Give 10 rounds of stable monitoring first
                drift_magnitude=1.0,  # Full rotation (was 0.8)
                affected_fraction=1.0  # All clients
            )
        ],
        fedalert_params=FedAlertHyperparams(
            zscore_threshold=1.5,  # More sensitive (was 1.8)
            cusum_threshold=4.0,   # More sensitive (was 5.0)
            critical_mass=0.10,
            recovery_duration=15
        )
    )


def get_staggered_drift_config() -> ExperimentConfig:
    """Configuration for staggered drift (groups drift at different times)"""
    return ExperimentConfig(
        name="staggered_drift",
        description="Group A drifts at round 60, Group B at round 120",
        num_clients=50,
        warmup_rounds=50,
        total_rounds=200,
        drift_configs=[
            DriftConfig(
                drift_type=DriftType.VIRTUAL,
                drift_round=60,
                drift_magnitude=1.0,
                affected_clients=list(range(0, 25))  # First half
            ),
            DriftConfig(
                drift_type=DriftType.VIRTUAL,
                drift_round=120,
                drift_magnitude=1.0,
                affected_clients=list(range(25, 50))  # Second half
            )
        ],
        fedalert_params=FedAlertHyperparams(
            zscore_threshold=1.5,
            cusum_threshold=4.0,
            critical_mass=0.10,
            recovery_duration=15
        )
    )


def get_real_drift_config() -> ExperimentConfig:
    """Configuration for real drift (label permutation) - causes dramatic accuracy drop"""
    return ExperimentConfig(
        name="real_drift",
        description="Label permutation drift - should cause significant accuracy drop",
        num_clients=50,
        warmup_rounds=50,
        total_rounds=200,
        drift_configs=[
            DriftConfig(
                drift_type=DriftType.REAL,  # Label permutation
                drift_round=60,
                drift_magnitude=1.0,
                affected_fraction=0.5
            )
        ],
        fedalert_params=FedAlertHyperparams(
            zscore_threshold=1.5,
            cusum_threshold=4.0,
            critical_mass=0.10,
            recovery_duration=15
        )
    )


def get_gradual_drift_config() -> ExperimentConfig:
    """Configuration for gradual drift experiment"""
    return ExperimentConfig(
        name="gradual_drift",
        description="Gradual drift over 30 rounds starting at round 60",
        num_clients=50,
        warmup_rounds=50,
        total_rounds=150,
        drift_configs=[
            DriftConfig(
                drift_type=DriftType.GRADUAL,
                drift_round=60,
                drift_magnitude=0.8,
                drift_duration=30,
                affected_fraction=0.5
            )
        ]
    )


def get_multi_drift_type_config() -> ExperimentConfig:
    """Configuration comparing different drift types"""
    return ExperimentConfig(
        name="drift_type_comparison",
        description="Compare virtual, real, and label drift",
        num_clients=50,
        warmup_rounds=40,
        total_rounds=120,
        drift_configs=[
            DriftConfig(
                drift_type=DriftType.VIRTUAL,
                drift_round=50,
                drift_magnitude=0.8,
                affected_fraction=0.5
            )
        ]
        # Note: Run separately for each drift type
    )


def get_ablation_config() -> ExperimentConfig:
    """Configuration for ablation study"""
    return ExperimentConfig(
        name="ablation_study",
        description="Compare FedAlert variants (full, gradient-only, CUSUM-only)",
        num_clients=50,
        warmup_rounds=40,
        total_rounds=120,
        drift_configs=[
            DriftConfig(
                drift_type=DriftType.VIRTUAL,
                drift_round=50,
                drift_magnitude=0.8,
                affected_fraction=0.5
            )
        ]
    )


def get_sensitivity_config() -> ExperimentConfig:
    """Configuration for sensitivity analysis"""
    return ExperimentConfig(
        name="sensitivity_analysis",
        description="Evaluate hyperparameter sensitivity",
        num_clients=50,
        warmup_rounds=40,
        total_rounds=100,
        seeds=[42, 123, 456],  # Fewer seeds for faster grid search
        drift_configs=[
            DriftConfig(
                drift_type=DriftType.VIRTUAL,
                drift_round=50,
                drift_magnitude=0.8,
                affected_fraction=0.5
            )
        ]
    )
