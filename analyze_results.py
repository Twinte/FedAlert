"""
FedAlert Results Analysis and Visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import ast
import json


def parse_dict_column(col):
    """Parse string representation of dict to actual dict"""
    if isinstance(col, str):
        try:
            return ast.literal_eval(col)
        except:
            return {}
    return col if isinstance(col, dict) else {}


def load_and_process_results(csv_path: str) -> pd.DataFrame:
    """Load results CSV and expand nested dict columns"""
    df = pd.read_csv(csv_path)
    
    # Parse dict columns
    for col in ['detection_latency', 'detection_metrics', 'recovery_metrics', 'communication_metrics']:
        if col in df.columns:
            df[col] = df[col].apply(parse_dict_column)
    
    # Expand metrics to columns
    expanded_rows = []
    for _, row in df.iterrows():
        flat_row = {
            'strategy': row['strategy'],
            'seed': row['seed'],
            'final_accuracy': row['final_accuracy'],
            'pre_drift_accuracy': row['pre_drift_accuracy'],
        }
        
        # Detection latency
        det_lat = row.get('detection_latency', {})
        flat_row['detection_latency'] = det_lat.get('overall', float('inf'))
        
        # Detection metrics
        det_met = row.get('detection_metrics', {})
        flat_row['precision'] = det_met.get('precision', 0)
        flat_row['recall'] = det_met.get('recall', 0)
        flat_row['f1_score'] = det_met.get('f1_score', 0)
        flat_row['fpr'] = det_met.get('false_positive_rate', 0)
        flat_row['fnr'] = det_met.get('false_negative_rate', 1)
        
        # Communication metrics
        comm_met = row.get('communication_metrics', {})
        flat_row['total_updates'] = comm_met.get('total_model_updates', 0)
        flat_row['baseline_updates'] = comm_met.get('baseline_updates', 0)
        flat_row['update_reduction_pct'] = comm_met.get('update_reduction_percent', 0)
        
        # Recovery metrics
        rec_met = row.get('recovery_metrics', {})
        flat_row['recovery_time'] = rec_met.get('recovery_time', float('inf'))
        flat_row['accuracy_drop'] = rec_met.get('accuracy_drop', 0)
        flat_row['min_accuracy'] = rec_met.get('min_accuracy_after_drift', 0)
        
        expanded_rows.append(flat_row)
    
    return pd.DataFrame(expanded_rows)


def compute_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean and std for each strategy"""
    metrics = ['final_accuracy', 'detection_latency', 'precision', 'recall', 
               'f1_score', 'fpr', 'fnr', 'update_reduction_pct', 'accuracy_drop']
    
    summary_rows = []
    for strategy in df['strategy'].unique():
        strat_df = df[df['strategy'] == strategy]
        
        row = {'strategy': strategy, 'n_seeds': len(strat_df)}
        
        for metric in metrics:
            values = strat_df[metric].replace([np.inf, -np.inf], np.nan).dropna()
            if len(values) > 0:
                row[f'{metric}_mean'] = values.mean()
                row[f'{metric}_std'] = values.std()
            else:
                row[f'{metric}_mean'] = np.nan
                row[f'{metric}_std'] = np.nan
        
        summary_rows.append(row)
    
    return pd.DataFrame(summary_rows)


def create_comparison_plots(df: pd.DataFrame, output_dir: str = './'):
    """Create publication-quality comparison plots"""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    colors = {'FedAlert': '#2ecc71', 'FedAvg': '#e74c3c', 'FLAME': '#3498db', 'LossOnly': '#9b59b6'}
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. Final Accuracy Comparison
    ax = axes[0, 0]
    summary = df.groupby('strategy')['final_accuracy'].agg(['mean', 'std']).reset_index()
    bars = ax.bar(summary['strategy'], summary['mean'], 
                  yerr=summary['std'], capsize=5,
                  color=[colors.get(s, '#95a5a6') for s in summary['strategy']])
    ax.set_ylabel('Final Accuracy')
    ax.set_title('Final Accuracy Comparison')
    ax.set_ylim(0.5, 0.65)
    
    # 2. Detection Latency
    ax = axes[0, 1]
    # Filter out inf values for visualization
    lat_df = df[df['detection_latency'] < 100].copy()
    if len(lat_df) > 0:
        summary = lat_df.groupby('strategy')['detection_latency'].agg(['mean', 'std']).reset_index()
        bars = ax.bar(summary['strategy'], summary['mean'],
                      yerr=summary['std'], capsize=5,
                      color=[colors.get(s, '#95a5a6') for s in summary['strategy']])
    ax.set_ylabel('Detection Latency (rounds)')
    ax.set_title('Detection Latency (lower is better)')
    
    # 3. Communication Cost
    ax = axes[1, 0]
    summary = df.groupby('strategy')['total_updates'].agg(['mean', 'std']).reset_index()
    bars = ax.bar(summary['strategy'], summary['mean'],
                  yerr=summary['std'], capsize=5,
                  color=[colors.get(s, '#95a5a6') for s in summary['strategy']])
    ax.set_ylabel('Total Model Updates')
    ax.set_title('Communication Cost (lower is better)')
    ax.axhline(y=1600, color='red', linestyle='--', label='Baseline (FedAvg)')
    ax.legend()
    
    # 4. Precision vs FPR Trade-off
    ax = axes[1, 1]
    for strategy in df['strategy'].unique():
        strat_df = df[df['strategy'] == strategy]
        ax.scatter(strat_df['fpr'], strat_df['precision'], 
                   label=strategy, s=100, alpha=0.7,
                   color=colors.get(strategy, '#95a5a6'))
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('Precision')
    ax.set_title('Precision vs FPR Trade-off')
    ax.legend()
    ax.set_xlim(-0.02, 0.25)
    ax.set_ylim(0, 1)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'comparison_plots.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved comparison plots to {output_dir / 'comparison_plots.png'}")


def create_detailed_metrics_table(df: pd.DataFrame) -> str:
    """Create a detailed metrics table in markdown format"""
    summary = compute_summary_statistics(df)
    
    table = """
## Experimental Results Summary

| Strategy | Final Acc. | Det. Latency | Precision | Recall | F1 | FPR | Update Red. |
|----------|------------|--------------|-----------|--------|------|-----|-------------|
"""
    
    for _, row in summary.iterrows():
        strategy = row['strategy']
        
        def fmt(metric, pct=False):
            mean = row.get(f'{metric}_mean', np.nan)
            std = row.get(f'{metric}_std', np.nan)
            if np.isnan(mean):
                return 'N/A'
            if pct:
                return f'{mean*100:.1f}±{std*100:.1f}%'
            return f'{mean:.3f}±{std:.3f}'
        
        def fmt_lat():
            mean = row.get('detection_latency_mean', np.nan)
            std = row.get('detection_latency_std', np.nan)
            if np.isnan(mean) or mean > 100:
                return '∞'
            return f'{mean:.1f}±{std:.1f}'
        
        table += f"| {strategy} | {fmt('final_accuracy', True)} | {fmt_lat()} | "
        table += f"{fmt('precision')} | {fmt('recall')} | {fmt('f1_score')} | "
        table += f"{fmt('fpr')} | {fmt('update_reduction_pct')}% |\n"
    
    return table


def diagnose_issues(df: pd.DataFrame) -> str:
    """Diagnose potential issues in the results"""
    report = """
## Diagnostic Report

### Issue Analysis
"""
    
    # Check FedAlert communication
    fedalert_df = df[df['strategy'] == 'FedAlert']
    if len(fedalert_df) > 0:
        avg_reduction = fedalert_df['update_reduction_pct'].mean()
        report += f"""
**1. FedAlert Communication Savings: {avg_reduction:.1f}%**
- Expected: 70-80% during monitoring phases
- Observed: {avg_reduction:.1f}%
- Issue: Updates are being sent even during monitoring mode
- Fix: Ensure monitoring mode only sends 1-bit alerts, not model updates
"""
    
    # Check detection metrics
    for strategy in df['strategy'].unique():
        strat_df = df[df['strategy'] == strategy]
        avg_recall = strat_df['recall'].mean()
        avg_fpr = strat_df['fpr'].mean()
        
        if avg_recall < 0.1 and strategy == 'FedAlert':
            report += f"""
**2. {strategy} Low Recall: {avg_recall:.3f}**
- Very few drifted clients are being detected
- Possible causes:
  - z-score threshold too high (current: 1.8)
  - CUSUM threshold too high (current: 5.0)
  - Baseline not properly calibrated
"""
        
        if avg_fpr > 0.15:
            report += f"""
**3. {strategy} High FPR: {avg_fpr:.3f}**
- Too many false alarms before drift
- Possible causes:
  - Threshold too low
  - Natural variance being detected as drift
"""
    
    # Check if drift is actually impactful
    accuracy_drops = df.groupby('strategy')['accuracy_drop'].mean()
    report += f"""
**4. Drift Impact Analysis**
- Average accuracy drop after drift:
"""
    for strategy, drop in accuracy_drops.items():
        report += f"  - {strategy}: {drop:.4f}\n"
    
    if accuracy_drops.mean() < 0.01:
        report += """
- Warning: Drift appears to have minimal impact on accuracy
- This could mean:
  - Drift magnitude too low
  - Model adapts quickly
  - Drift injection not working as expected
"""
    
    return report


def main():
    """Main analysis function"""
    # Load results
    csv_path = '/mnt/user-data/uploads/all_results.csv'
    df = load_and_process_results(csv_path)
    
    print("="*60)
    print("FEDALERT EXPERIMENT ANALYSIS")
    print("="*60)
    
    # Summary statistics
    summary = compute_summary_statistics(df)
    print("\n### Summary Statistics ###")
    print(summary.to_string())
    
    # Create plots
    create_comparison_plots(df, '/mnt/user-data/outputs/')
    
    # Detailed table
    table = create_detailed_metrics_table(df)
    print(table)
    
    # Diagnostic report
    report = diagnose_issues(df)
    print(report)
    
    # Save analysis report
    with open('/mnt/user-data/outputs/analysis_report.md', 'w') as f:
        f.write("# FedAlert Experiment Analysis\n\n")
        f.write(table)
        f.write(report)
    
    print("\nAnalysis complete. Files saved to /mnt/user-data/outputs/")


if __name__ == "__main__":
    main()
