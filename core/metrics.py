"""
FedAlert Metrics Tracker
Comprehensive metrics for drift detection evaluation
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Set, Optional, Any
from collections import defaultdict
import json


@dataclass
class RoundMetrics:
    """Metrics for a single round"""
    round_num: int
    
    # Performance
    global_accuracy: float
    global_loss: float
    group_accuracies: Dict[str, float] = field(default_factory=dict)
    
    # Detection
    alerts_triggered: int = 0
    alerts_zscore: int = 0
    alerts_cusum: int = 0
    alerted_clients: Set[int] = field(default_factory=set)
    
    # Ground truth
    actually_drifted_clients: Set[int] = field(default_factory=set)
    drift_active: bool = False
    
    # Communication
    model_updates_sent: int = 0
    bits_transmitted: int = 0  # 1-bit alerts
    
    # System state
    system_state: str = "monitoring"  # monitoring, mitigating, recalibrating
    
    # Timing (optional)
    wall_time_seconds: float = 0.0


class MetricsTracker:
    """
    Track and compute all metrics for drift detection evaluation
    """
    
    def __init__(self, 
                 drift_rounds: List[int],
                 drifted_clients_by_round: Dict[int, Set[int]],
                 total_clients: int):
        """
        Args:
            drift_rounds: List of rounds when drift occurs
            drifted_clients_by_round: Mapping from round -> set of clients that drift
            total_clients: Total number of clients in the system
        """
        self.drift_rounds = sorted(drift_rounds)
        self.drifted_clients_by_round = drifted_clients_by_round
        self.total_clients = total_clients
        
        # Cumulative tracking
        self.currently_drifted_clients: Set[int] = set()
        
        # Round-by-round metrics
        self.round_metrics: List[RoundMetrics] = []
        
        # Detection tracking
        self.first_detection_round: Optional[int] = None
        self.detection_events: List[Dict[str, Any]] = []
        
        # Communication tracking
        self.total_model_updates = 0
        self.total_alert_bits = 0
        
    def update_drifted_clients(self, round_num: int):
        """Update which clients are currently drifted based on round"""
        if round_num in self.drifted_clients_by_round:
            self.currently_drifted_clients.update(
                self.drifted_clients_by_round[round_num]
            )
    
    def record_round(self,
                     round_num: int,
                     global_accuracy: float,
                     global_loss: float,
                     client_alerts: Dict[int, int],
                     alert_types: Dict[int, str],  # 'zscore', 'cusum', 'both'
                     model_updates_sent: int,
                     system_state: str,
                     group_accuracies: Optional[Dict[str, float]] = None,
                     wall_time: float = 0.0):
        """Record metrics for a single round"""
        
        # Update drift state
        self.update_drifted_clients(round_num)
        
        # Count alerts by type
        alerted = set(c for c, a in client_alerts.items() if a == 1)
        alerts_zscore = sum(1 for c, t in alert_types.items() if t in ['zscore', 'both'])
        alerts_cusum = sum(1 for c, t in alert_types.items() if t in ['cusum', 'both'])
        
        # Create round metrics
        metrics = RoundMetrics(
            round_num=round_num,
            global_accuracy=global_accuracy,
            global_loss=global_loss,
            group_accuracies=group_accuracies or {},
            alerts_triggered=len(alerted),
            alerts_zscore=alerts_zscore,
            alerts_cusum=alerts_cusum,
            alerted_clients=alerted,
            actually_drifted_clients=self.currently_drifted_clients.copy(),
            drift_active=len(self.currently_drifted_clients) > 0,
            model_updates_sent=model_updates_sent,
            bits_transmitted=len(client_alerts),  # 1 bit per active client
            system_state=system_state,
            wall_time_seconds=wall_time
        )
        
        self.round_metrics.append(metrics)
        
        # Update cumulative counters
        self.total_model_updates += model_updates_sent
        self.total_alert_bits += len(client_alerts)
        
        # Track first detection
        if (self.first_detection_round is None and 
            len(alerted) > 0 and 
            len(self.currently_drifted_clients) > 0):
            self.first_detection_round = round_num
            self.detection_events.append({
                'round': round_num,
                'type': 'first_detection',
                'alerted_clients': list(alerted),
                'actual_drifted': list(self.currently_drifted_clients)
            })
    
    def compute_detection_latency(self) -> Dict[str, float]:
        """Compute detection latency for each drift event"""
        latencies = {}
        
        for drift_round in self.drift_rounds:
            # Find first round after drift where we detect
            detected_round = None
            for m in self.round_metrics:
                if m.round_num >= drift_round and m.alerts_triggered > 0:
                    detected_round = m.round_num
                    break
            
            if detected_round is not None:
                latencies[f'drift_{drift_round}'] = detected_round - drift_round
            else:
                latencies[f'drift_{drift_round}'] = float('inf')
        
        # Overall latency (first drift)
        if self.drift_rounds and self.first_detection_round is not None:
            latencies['overall'] = self.first_detection_round - self.drift_rounds[0]
        else:
            latencies['overall'] = float('inf')
        
        return latencies
    
    def compute_detection_metrics(self) -> Dict[str, float]:
        """Compute precision, recall, F1 for drift detection"""
        
        # Aggregate across all post-drift rounds
        true_positives = 0
        false_positives = 0
        false_negatives = 0
        true_negatives = 0
        
        first_drift = self.drift_rounds[0] if self.drift_rounds else float('inf')
        
        for m in self.round_metrics:
            alerted = m.alerted_clients
            actually_drifted = m.actually_drifted_clients
            
            # All clients that participated this round (approximation)
            # In practice, we only see active clients
            all_clients = set(range(self.total_clients))
            
            if m.round_num < first_drift:
                # Before drift: any alert is false positive
                false_positives += len(alerted)
                true_negatives += len(all_clients) - len(alerted)
            else:
                # After drift
                # TP: Alerted AND actually drifted
                tp = len(alerted & actually_drifted)
                true_positives += tp
                
                # FP: Alerted but NOT drifted
                fp = len(alerted - actually_drifted)
                false_positives += fp
                
                # FN: Drifted but NOT alerted
                fn = len(actually_drifted - alerted)
                false_negatives += fn
                
                # TN: Neither alerted nor drifted
                tn = len(all_clients - alerted - actually_drifted)
                true_negatives += tn
        
        # Compute rates
        total_positive = true_positives + false_negatives
        total_negative = false_positives + true_negatives
        total_predicted_positive = true_positives + false_positives
        
        precision = true_positives / max(total_predicted_positive, 1)
        recall = true_positives / max(total_positive, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-8)
        
        fpr = false_positives / max(total_negative, 1)
        fnr = false_negatives / max(total_positive, 1)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'false_positive_rate': fpr,
            'false_negative_rate': fnr,
            'true_positives': true_positives,
            'false_positives': false_positives,
            'false_negatives': false_negatives,
            'true_negatives': true_negatives
        }
    
    def compute_communication_metrics(self, baseline_updates: int) -> Dict[str, float]:
        """Compute communication efficiency metrics"""
        
        return {
            'total_model_updates': self.total_model_updates,
            'total_alert_bits': self.total_alert_bits,
            'baseline_updates': baseline_updates,
            'update_reduction': 1 - (self.total_model_updates / max(baseline_updates, 1)),
            'update_reduction_percent': (1 - self.total_model_updates / max(baseline_updates, 1)) * 100,
            'avg_updates_per_round': self.total_model_updates / max(len(self.round_metrics), 1)
        }
    
    def compute_recovery_metrics(self, pre_drift_accuracy: float) -> Dict[str, float]:
        """Compute how well the system recovers after drift"""
        
        if not self.drift_rounds:
            return {}
        
        first_drift = self.drift_rounds[0]
        
        # Find minimum accuracy after drift
        post_drift_metrics = [m for m in self.round_metrics if m.round_num >= first_drift]
        if not post_drift_metrics:
            return {}
        
        min_accuracy = min(m.global_accuracy for m in post_drift_metrics)
        final_accuracy = post_drift_metrics[-1].global_accuracy
        
        # Find recovery round (when accuracy returns to within 5% of pre-drift)
        recovery_threshold = pre_drift_accuracy * 0.95
        recovery_round = None
        for m in post_drift_metrics:
            if m.global_accuracy >= recovery_threshold:
                recovery_round = m.round_num
                break
        
        recovery_time = recovery_round - first_drift if recovery_round else float('inf')
        
        return {
            'pre_drift_accuracy': pre_drift_accuracy,
            'min_accuracy_after_drift': min_accuracy,
            'final_accuracy': final_accuracy,
            'accuracy_drop': pre_drift_accuracy - min_accuracy,
            'accuracy_recovery': final_accuracy - min_accuracy,
            'recovery_round': recovery_round,
            'recovery_time': recovery_time,
            'recovery_ratio': final_accuracy / max(pre_drift_accuracy, 1e-8)
        }
    
    def get_summary(self, baseline_updates: int = None) -> Dict[str, Any]:
        """Get comprehensive summary of all metrics"""
        
        # Pre-drift accuracy for recovery metrics
        if self.drift_rounds:
            pre_drift = [m for m in self.round_metrics 
                        if m.round_num < self.drift_rounds[0]]
            pre_drift_acc = pre_drift[-1].global_accuracy if pre_drift else 0.5
        else:
            pre_drift_acc = 0.5
        
        summary = {
            'detection_latency': self.compute_detection_latency(),
            'detection_metrics': self.compute_detection_metrics(),
            'recovery_metrics': self.compute_recovery_metrics(pre_drift_acc)
        }
        
        if baseline_updates is not None:
            summary['communication_metrics'] = self.compute_communication_metrics(baseline_updates)
        
        # Add final stats
        if self.round_metrics:
            summary['final_accuracy'] = self.round_metrics[-1].global_accuracy
            summary['total_rounds'] = len(self.round_metrics)
        
        return summary
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert round metrics to DataFrame"""
        records = []
        for m in self.round_metrics:
            record = {
                'round': m.round_num,
                'accuracy': m.global_accuracy,
                'loss': m.global_loss,
                'alerts': m.alerts_triggered,
                'alerts_zscore': m.alerts_zscore,
                'alerts_cusum': m.alerts_cusum,
                'drift_active': m.drift_active,
                'num_drifted_clients': len(m.actually_drifted_clients),
                'model_updates': m.model_updates_sent,
                'system_state': m.system_state,
                'wall_time': m.wall_time_seconds
            }
            # Add group accuracies
            for group, acc in m.group_accuracies.items():
                record[f'accuracy_{group}'] = acc
            records.append(record)
        
        return pd.DataFrame(records)
    
    def save(self, path: str):
        """Save metrics to files"""
        # Save DataFrame
        df = self.to_dataframe()
        df.to_csv(f"{path}_rounds.csv", index=False)
        
        # Save summary
        summary = self.get_summary()
        with open(f"{path}_summary.json", 'w') as f:
            # Convert any non-serializable types
            def convert(obj):
                if isinstance(obj, set):
                    return list(obj)
                if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
                    return str(obj)
                return obj
            
            json.dump(summary, f, indent=2, default=convert)


class MultiRunMetricsAggregator:
    """Aggregate metrics across multiple random seeds"""
    
    def __init__(self):
        self.run_summaries: List[Dict[str, Any]] = []
        self.run_dataframes: List[pd.DataFrame] = []
    
    def add_run(self, tracker: MetricsTracker, seed: int, baseline_updates: int = None):
        """Add results from a single run"""
        summary = tracker.get_summary(baseline_updates)
        summary['seed'] = seed
        self.run_summaries.append(summary)
        
        df = tracker.to_dataframe()
        df['seed'] = seed
        self.run_dataframes.append(df)
    
    def get_aggregated_metrics(self) -> Dict[str, Dict[str, float]]:
        """Compute mean and std across runs"""
        if not self.run_summaries:
            return {}
        
        # Flatten nested metrics
        flat_metrics = defaultdict(list)
        
        for summary in self.run_summaries:
            for key, value in summary.items():
                if isinstance(value, dict):
                    for subkey, subvalue in value.items():
                        if isinstance(subvalue, (int, float)) and not np.isinf(subvalue):
                            flat_metrics[f"{key}.{subkey}"].append(subvalue)
                elif isinstance(value, (int, float)) and not np.isinf(value):
                    flat_metrics[key].append(value)
        
        # Compute statistics
        aggregated = {}
        for key, values in flat_metrics.items():
            if values:
                aggregated[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'n': len(values)
                }
        
        return aggregated
    
    def get_combined_dataframe(self) -> pd.DataFrame:
        """Get combined DataFrame with all runs"""
        if not self.run_dataframes:
            return pd.DataFrame()
        return pd.concat(self.run_dataframes, ignore_index=True)
    
    def get_summary_with_ci(self, confidence: float = 0.95) -> pd.DataFrame:
        """Get summary with confidence intervals"""
        from scipy import stats as scipy_stats
        
        aggregated = self.get_aggregated_metrics()
        
        records = []
        for metric, stats in aggregated.items():
            n = stats['n']
            mean = stats['mean']
            std = stats['std']
            
            # Confidence interval
            if n > 1:
                se = std / np.sqrt(n)
                ci = scipy_stats.t.ppf((1 + confidence) / 2, n - 1) * se
            else:
                ci = 0
            
            records.append({
                'metric': metric,
                'mean': mean,
                'std': std,
                'ci_lower': mean - ci,
                'ci_upper': mean + ci,
                'n_runs': n
            })
        
        return pd.DataFrame(records)
