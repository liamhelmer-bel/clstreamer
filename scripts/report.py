"""Regenerate comparison tables and standalone figures from saved measurements."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results'
LABELS = {'tfidf_word': 'Word TF–IDF', 'tfidf_char': 'Char TF–IDF',
          'minilm_linear': 'Frozen MiniLM', 'decoder_pooling_refined': 'Selected decoder',
          'decoder_int8_refit': 'Decoder int8 + refit', 'minilm_int8_refit': 'MiniLM int8 + refit',
          'minilm_supervised_finetune': 'Fine-tuned MiniLM', 'decoder_full_last': 'Full decoder last token'}


def table(rows, columns):
    """Markdown without requiring the optional tabulate dependency."""
    lines = ['| ' + ' | '.join(title for _, title in columns) + ' |',
             '| ' + ' | '.join('---' for _ in columns) + ' |']
    for row in rows:
        values = []
        for key, _ in columns:
            value = row.get(key, '—')
            values.append(f'{value:,.3f}' if isinstance(value, float) else str(value))
        lines.append('| ' + ' | '.join(values) + ' |')
    return '\n'.join(lines)


def plot_tradeoffs(profiles):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
    colors = dict(zip(LABELS, plt.get_cmap('tab10').colors))
    for ax, dataset in zip(axes, ['bgl', 'csic', 'clinc']):
        for row in profiles:
            if row['dataset'] != dataset or row['device'] != 'cpu' or row['threads'] != 4:
                continue
            ax.scatter(row['records_per_second'], row['macro_f1'], s=70,
                       color=colors[row['method']], label=LABELS[row['method']])
        ax.set(xscale='log', xlabel='Records/s (batch 32, CPU 4 threads)',
               ylabel='Held-out macro F1', title=dataset.upper(), ylim=(0.4, 1.01))
        ax.grid(alpha=.2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=4, fontsize=9)
    for extension in ['png', 'svg']:
        fig.savefig(OUT / f'accuracy_throughput.{extension}', dpi=180)
    plt.close(fig)


def plot_layers(results):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout='constrained')
    for ax, (dataset, result) in zip(axes, results['datasets'].items()):
        for pooling in ['last', 'mean']:
            rows = [r for r in result['layer_sweep'] if r['pooling'] == pooling]
            ax.plot([r['depth'] for r in rows], [r['val_f1'] for r in rows], marker='o', label=pooling)
        ax.set(xlabel='Transformer block', ylabel='Validation macro F1', title=dataset.upper(),
               xticks=[6, 12, 18, 24, 30])
        ax.grid(alpha=.2)
        ax.legend()
    for extension in ['png', 'svg']:
        fig.savefig(OUT / f'layer_sweep.{extension}', dpi=180)
    plt.close(fig)


def plot_rare_pr():
    fig, ax = plt.subplots(figsize=(6.5, 4), layout='constrained')
    with np.load(OUT / 'run1/bgl_predictions.npz') as predictions:
        y = predictions['y']
        for method in ['tfidf_word', 'tfidf_char', 'minilm_linear', 'decoder_pooling_refined']:
            probability = predictions[method][:, 1]
            precision, recall, _ = precision_recall_curve(y, probability)
            ap = average_precision_score(y, probability)
            ax.step(recall, precision, where='post', label=f'{LABELS[method]} (AP {ap:.3f})')
    ax.set(xlabel='Anomaly recall', ylabel='Precision', title='BGL: only 10 held-out anomalies',
           xlim=(0, 1.01), ylim=(0, 1.05))
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    for extension in ['png', 'svg']:
        fig.savefig(OUT / f'bgl_precision_recall.{extension}', dpi=180)
    plt.close(fig)


def main():
    results = json.loads((OUT / 'run1/results.json').read_text())
    profiles = [json.loads(p.read_text()) for p in sorted((OUT / 'profiles').glob('*.json'))]
    finetuned = [json.loads(p.read_text()) for p in sorted((OUT / 'finetune').glob('*.json'))]
    http = json.loads((OUT / 'http_refinements.json').read_text())
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (list, dict))}
                  for r in profiles + finetuned]).to_csv(OUT / 'comparison.csv', index=False)
    chunks = ['# Measured tables\n\nGenerated with `python scripts/report.py`; see [REPORT.md](REPORT.md) for interpretation.']
    cpu = [r for r in profiles if r['device'] == 'cpu' and r['threads'] == 4]
    chunks += ['## CPU: identical test splits, four threads, batch 32\n\n' + table(cpu, [
        ('dataset', 'Task'), ('method', 'Method'), ('accuracy', 'Accuracy'), ('macro_f1', 'Macro F1'),
        ('records_per_second', 'Records/s'), ('cpu_ms_per_record', 'CPU ms/record'),
        ('cpu_percent_one_core', 'CPU % (one core = 100)'),
        ('single_p50_ms', 'Single p50 ms'), ('single_p95_ms', 'Single p95 ms'),
        ('batch_p50_ms', 'Batch p50 ms'), ('batch_p95_ms', 'Batch p95 ms'),
        ('incremental_peak_rss_mib', 'Incremental RSS MiB'), ('model_mib', 'Model MiB')])]
    gpu = [r for r in profiles if r['device'] != 'cpu']
    chunks += ['## Radeon 8060S: same model configurations\n\n' + table(gpu, [
        ('dataset', 'Task'), ('method', 'Method'), ('dtype', 'Precision'), ('accuracy', 'Accuracy'),
        ('macro_f1', 'Macro F1'), ('records_per_second', 'Records/s'),
        ('cpu_ms_per_record', 'CPU ms/record'), ('single_p50_ms', 'Single p50 ms'),
        ('single_p95_ms', 'Single p95 ms'), ('batch_p50_ms', 'Batch p50 ms'),
        ('batch_p95_ms', 'Batch p95 ms'), ('gpu_peak_allocated_mib', 'GPU peak MiB')])]
    chunks += ['## CPU thread sweep: CLINC\n\n' + table([
        r for r in profiles if r['device'] == 'cpu' and r['dataset'] == 'clinc'
        and r['method'] in ['minilm_linear', 'decoder_pooling_refined']], [
        ('method', 'Method'), ('threads', 'Threads'), ('records_per_second', 'Records/s'),
        ('cpu_ms_per_record', 'CPU ms/record'), ('cpu_percent_one_core', 'CPU % (one core = 100)')])]
    first_rows = [{**r} for d in results['datasets'].values() for r in d['rows']
                  if r['method'] in ['decoder_full_last', 'decoder_truncated_last', 'decoder_lowrank4',
                                     'decoder_pooling_refined', 'decoder_int8']]
    chunks += ['## First run and pooling/precision ablations\n\n' + table(first_rows, [
        ('dataset', 'Task'), ('method', 'Method'), ('depth', 'Depth'), ('pooling', 'Pooling'),
        ('val_f1', 'Validation F1'), ('macro_f1', 'Test F1'), ('accuracy', 'Test accuracy')])]
    chunks += ['## Rare anomaly metrics: BGL\n\n' + table([r for r in cpu if r['dataset'] == 'bgl'], [
        ('method', 'Method'), ('precision', 'Precision'), ('recall', 'Recall'),
        ('false_positive_rate', 'FPR'), ('average_precision', 'Average precision'), ('auroc', 'ROC AUC')])]
    calibrated = json.loads((OUT / 'bgl_calibration.json').read_text())
    chunks += ['## BGL validation-chosen decision thresholds\n\n' + table([
        {'method': r['method'], 'policy': r['policy'], **r['test']} for r in calibrated], [
        ('method', 'Method'), ('policy', 'Threshold selection'), ('threshold', 'Threshold'),
        ('macro_f1', 'Test F1'), ('precision', 'Precision'), ('recall', 'Recall'),
        ('false_positive_rate', 'Test FPR'), ('tp', 'TP'), ('fp', 'FP')])]
    chunks += ['## Supervised MiniLM fine-tuning\n\n' + table(finetuned, [
        ('dataset', 'Task'), ('selected_epoch', 'Selected epoch'), ('val_f1', 'Validation F1'), ('macro_f1', 'Test F1'),
        ('accuracy', 'Accuracy'), ('fit_wall_s', 'Fit wall s'), ('fit_cpu_s', 'Fit CPU s'),
        ('records_per_second', 'Records/s GPU'), ('cpu_ms_per_record', 'CPU ms/record')])]
    cascades = [r for d in results['datasets'].values() for r in d['rows'] if r['method'].startswith('cascade')]
    chunks += ['## Confidence cascade\n\n' + table(cascades, [
        ('dataset', 'Task'), ('method', 'Validation route target'),
        ('test_routed_fraction', 'Actual test routed fraction'), ('macro_f1', 'Test F1')])]
    ood = results['datasets']['clinc']['ood'] + json.loads((OUT / 'ood_baselines.json').read_text())
    chunks += ['## CLINC out-of-scope detection\n\n' + table(ood, [
        ('method', 'Detector'), ('actual_rank', 'PCA rank'), ('ood_auroc', 'OOD AUROC'),
        ('id_acceptance', 'ID acceptance'), ('ood_recall', 'OOS recall')])]
    chunks += ['## HTTP input refinements (exploratory)\n\n' + table(http, [
        ('method', 'Method'), ('max_length', 'Token limit'), ('url_decode', 'URL decode'),
        ('val_f1', 'Validation F1'), ('macro_f1', 'Test F1'), ('accuracy', 'Accuracy'),
        ('test_truncation_fraction', 'Truncated fraction'), ('records_per_second', 'Records/s'),
        ('device', 'Device')])]
    (OUT / 'TABLES.md').write_text('\n\n'.join(chunks) + '\n')
    plot_tradeoffs(profiles)
    plot_layers(results)
    plot_rare_pr()
    print('Wrote results/TABLES.md, comparison.csv, accuracy_throughput.*, layer_sweep.*, bgl_precision_recall.*')


if __name__ == '__main__':
    main()
