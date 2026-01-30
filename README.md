# FedAlert Experiments

Communication-Efficient Edge Drift Detection via Gradient-Space Signatures

## Project Structure

```
fedalert_experiments/
├── core/                      # Core modules
│   ├── __init__.py           # Module exports
│   ├── config.py             # Experiment configuration
│   ├── data.py               # Data loading and partitioning
│   ├── drift.py              # Drift injection (virtual, real, label, gradual)
│   ├── fedalert.py           # FedAlert client/server implementation
│   ├── baselines.py          # Baseline implementations (FedAvg, FLAME, FedDrift, etc.)
│   ├── models.py             # Neural network architectures
│   └── metrics.py            # Comprehensive metrics tracking
├── run_experiments.py        # Unified experiment runner
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Run Global Drift Experiment
```bash
python run_experiments.py --experiment global_drift
```

### Run Staggered Drift Experiment
```bash
python run_experiments.py --experiment staggered_drift
```

### Run All Experiments
```bash
python run_experiments.py --experiment all
```

## Core Components

### 1. Configuration (`core/config.py`)

Define experiments using dataclasses:

```python
from core import ExperimentConfig, DriftConfig, DriftType

config = ExperimentConfig(
    name="my_experiment",
    num_clients=50,
    warmup_rounds=40,
    total_rounds=150,
    drift_configs=[
        DriftConfig(
            drift_type=DriftType.VIRTUAL,
            drift_round=50,
            drift_magnitude=0.8,
            affected_fraction=0.5
        )
    ]
)
```

### 2. Drift Types (`core/drift.py`)

- **Virtual Drift**: P(x) changes (rotation, noise, blur)
- **Real Drift**: P(y|x) changes (label permutation)
- **Label Drift**: P(y) changes (class distribution shift)
- **Gradual Drift**: Slow transition over multiple rounds
- **Recurring Drift**: Periodic drift patterns

### 3. Metrics (`core/metrics.py`)

Comprehensive tracking:
- Detection latency
- False positive/negative rates
- Precision, recall, F1 score
- Communication cost
- Recovery time

### 4. Baselines (`core/baselines.py`)

- **FedAvg**: Standard baseline (continuous training)
- **FLAME**: KS-test with adaptive threshold (Mavromatis et al., 2024)
- **FedDrift**: Multi-model clustering (Jothimurugesan et al., 2023)
- **ETFL**: Event-triggered FL (weight divergence)
- **LossOnly**: Simple loss z-score detection

## Running Custom Experiments

```python
from core import (
    ExperimentConfig, DriftConfig, DriftType,
    FedAlertHyperparams
)
from run_experiments import ExperimentRunner

# Configure experiment
config = ExperimentConfig(
    name="custom_experiment",
    dataset="CIFAR10",
    num_clients=50,
    seeds=[42, 123, 456],
    drift_configs=[
        DriftConfig(
            drift_type=DriftType.REAL,  # Label permutation
            drift_round=50,
            drift_magnitude=0.8,
            affected_fraction=0.5
        )
    ],
    fedalert_params=FedAlertHyperparams(
        zscore_threshold=1.8,
        cusum_threshold=5.0,
        critical_mass=0.10
    )
)

# Run experiment
runner = ExperimentRunner(config)
results = runner.run_comparison(
    strategies=['FedAlert', 'FedAvg', 'FLAME']
)
```

## Output Structure

```
results/
└── experiment_name/
    ├── config.json              # Experiment configuration
    ├── all_results.csv          # Combined results
    ├── FedAlert_summary.csv     # Aggregated metrics with CI
    ├── FedAvg_summary.csv
    └── FedAlert/
        ├── seed_42/
        │   ├── metrics_rounds.csv
        │   └── metrics_summary.json
        ├── seed_123/
        └── ...
```

## Key Metrics

| Metric | Description |
|--------|-------------|
| `detection_latency` | Rounds between drift and first detection |
| `false_positive_rate` | Alerts before drift / total opportunities |
| `false_negative_rate` | Missed drifted clients / total drifted |
| `update_reduction_percent` | Communication savings vs FedAvg |
| `recovery_time` | Rounds to recover 95% of pre-drift accuracy |

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{sousa2026fedalert,
  title={FedAlert: Communication-Efficient Edge Drift Detection via Gradient-Space Signatures},
  author={Sousa, John and ...},
  booktitle={ISCC},
  year={2026}
}
```

## License

MIT License
