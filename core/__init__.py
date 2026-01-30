"""
FedAlert Experiments Core Module
"""

from .config import (
    DriftConfig,
    DriftType,
    Strategy,
    FedAlertHyperparams,
    ExperimentConfig,
    get_global_drift_config,
    get_staggered_drift_config,
    get_gradual_drift_config,
    get_real_drift_config,
    get_ablation_config,
    get_sensitivity_config,
)

from .metrics import (
    RoundMetrics,
    MetricsTracker,
    MultiRunMetricsAggregator,
)

from .drift import (
    DriftInjector,
    DriftState,
    create_drift_scenario,
)

from .data import (
    FederatedDataLoader,
    create_data_loader,
)

from .models import (
    SimpleCNN,
    SimpleCNNNoBN,
    DeepCNN,
    MLP,
    create_model,
    count_parameters,
    get_model_size_mb,
    compute_gradient_norm,
    compute_weight_divergence,
    clone_model,
    average_models,
    trimmed_mean_models,
)

from .fedalert import (
    ClientBaseline,
    AlertInfo,
    FedAlertClient,
    FedAlertServer,
    FedAlertSystem,
)

from .baselines import (
    FedAvgClient,
    FedAvgServer,
    FLAMEClient,
    FLAMEServer,
    FedDriftClient,
    FedDriftServer,
    ETFLClient,
    LossOnlyClient,
    create_baseline_system,
)

__all__ = [
    # Config
    'DriftConfig', 'DriftType', 'Strategy', 'FedAlertHyperparams', 'ExperimentConfig',
    'get_global_drift_config', 'get_staggered_drift_config', 'get_gradual_drift_config',
    'get_real_drift_config', 'get_ablation_config', 'get_sensitivity_config',
    
    # Metrics
    'RoundMetrics', 'MetricsTracker', 'MultiRunMetricsAggregator',
    
    # Drift
    'DriftInjector', 'DriftState', 'create_drift_scenario',
    
    # Data
    'FederatedDataLoader', 'create_data_loader',
    
    # Models
    'SimpleCNN', 'SimpleCNNNoBN', 'DeepCNN', 'MLP', 'create_model',
    'count_parameters', 'get_model_size_mb', 'compute_gradient_norm',
    'compute_weight_divergence', 'clone_model', 'average_models', 'trimmed_mean_models',
    
    # FedAlert
    'ClientBaseline', 'AlertInfo', 'FedAlertClient', 'FedAlertServer', 'FedAlertSystem',
    
    # Baselines
    'FedAvgClient', 'FedAvgServer', 'FLAMEClient', 'FLAMEServer',
    'FedDriftClient', 'FedDriftServer', 'ETFLClient', 'LossOnlyClient',
    'create_baseline_system',
]
