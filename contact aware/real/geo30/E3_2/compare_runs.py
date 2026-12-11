#!/usr/bin/env python3
"""Side-by-side comparison of any number of E3_2 runs (OFF, AWARE, AWARE+AH,
AWARE+HIER, AWARE+AH+HIER, ...), e.g. one campaign over a contact plan.

Reads each run's e3_summary.json (+ tcp_analysis/tcp_summary.json) and writes
comparison.csv, comparison.md and, when matplotlib exists, accuracy and
time-breakdown figures. Runs must share trace, method family, seed and
duration; differences are reported, never silently mixed. Descriptive only.

  python3 compare_runs.py diloco/results/E3_2_diloco8_* --out diloco/comparisons/geo30
"""
import argparse
import csv
import json
import math
from pathlib import Path

from compare_pair import validation

MUST_MATCH = ('trace_sha256', 'dataset', 'seed', 'model', 'duration_s', 'max_epochs',
              'lr_schedule', 'lr', 'tc_applied', 'rate_scale')
METRICS = [
    ('run_success', 'run_success'),
    ('final_accuracy', 'final_observed_accuracy'),
    ('tta_50_s', 'time_to_accuracy_s.50'), ('tta_60_s', 'time_to_accuracy_s.60'),
    ('tta_70_s', 'time_to_accuracy_s.70'),
    ('acc_at_25pct', 'adaptive_control_metrics.accuracy_at_horizon_pct.25'),
    ('acc_at_50pct', 'adaptive_control_metrics.accuracy_at_horizon_pct.50'),
    ('acc_at_75pct', 'adaptive_control_metrics.accuracy_at_horizon_pct.75'),
    ('acc_at_100pct', 'adaptive_control_metrics.accuracy_at_horizon_pct.100'),
    ('acc_time_area', 'adaptive_control_metrics.accuracy_time_area_normalized'),
    ('compute_fraction', 'adaptive_control_metrics.compute_fraction_of_active_span'),
    ('gate_wait_fraction', 'adaptive_control_metrics.gate_wait_fraction_of_active_span'),
    ('rank_compute_s', 'adaptive_control_metrics.mean_rank_compute_s'),
    ('rank_gate_wait_s', 'adaptive_control_metrics.mean_rank_gate_wait_s'),
    ('rank_sync_s', 'adaptive_control_metrics.mean_rank_sync_s'),
    ('rank_intra_sync_s', 'adaptive_control_metrics.mean_rank_intra_sync_s'),
    ('steps_total', 'total_logged_optimizer_steps'),
    ('steps_in_outage', 'adaptive_control_metrics.optimizer_steps_in_comm_outage'),
    ('steps_in_outage_frac', 'adaptive_control_metrics.fraction_of_steps_in_comm_outage'),
    ('global_syncs_per_rank', 'adaptive_control_metrics.global_syncs_per_rank'),
    ('intra_syncs_per_rank', 'adaptive_control_metrics.intra_plane_syncs_per_rank'),
    ('defer_local_decisions', 'adaptive_control_metrics.defer_local_decisions'),
    ('effective_H_median', 'adaptive_control_metrics.effective_global_H.median'),
    ('effective_H_max', 'adaptive_control_metrics.effective_global_H.max'),
    ('sync_gap_median_s', 'adaptive_control_metrics.global_sync_gap_s.median'),
    ('sync_gap_max_s', 'adaptive_control_metrics.global_sync_gap_s.max'),
    ('rel_drift_median', 'adaptive_control_metrics.relative_client_drift.median'),
    ('rel_drift_p95', 'adaptive_control_metrics.relative_client_drift.p95'),
    ('contacts_used', 'adaptive_control_metrics.contact_windows_with_global_sync'),
    ('contacts_total', 'adaptive_control_metrics.contact_windows_total'),
    ('gpu_energy_kj', 'adaptive_control_metrics.gpu_energy_j_total'),
    ('energy_to_60_kj', 'adaptive_control_metrics.gpu_energy_j_to_target.60'),
    ('outage_exposed_rate', 'transport_outage_exposure_rate'),
    ('observed_failures', 'observed_failures'),
    ('completed_logical_gb', 'completed_logical_bytes'),
    ('tcp_retx_ratio_pct', 'tcp.retx_ratio_pct'),
    ('tcp_aborted_on_timeout', 'tcp.aborted_on_timeout'),
    ('tcp_rto_timeouts', 'tcp.nstat_deltas_total.TcpExtTCPTimeouts'),
    ('tcp_max_backoff', 'tcp.max_backoff'),
    ('tcp_recovery_max_s', 'tcp.recovery_upper_s_max'),
]


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def dig(obj, dotted):
    for part in dotted.split('.'):
        if not isinstance(obj, dict) or part not in obj:
            return None
        obj = obj[part]
    return obj


def variant(config):
    mode = config.get('schedule_mode', '?')
    ext = config.get('adaptive_control') or {}
    tags = [mode]
    if ext.get('adaptive_h'):
        tags.append(f"AH{ext['adaptive_h']['max_local_steps']}")
    if ext.get('hierarchical'):
        tags.append(f"HIER{ext['hierarchical']['global_h']}")
    return '+'.join(tags)


def scale(name, value):
    if value is None or isinstance(value, bool):
        return value
    if name.endswith('_kj'):
        return value / 1e3
    if name.endswith('_gb'):
        return value / 1e9
    return value


def fmt(v):
    if v is None:
        return ''
    if isinstance(v, float):
        return f'{v:.4g}' if math.isfinite(v) else ''
    return str(v)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--allow-mismatch', action='store_true')
    a = ap.parse_args()
    runs = []
    for d in a.runs:
        cfg, summary = load(d / 'e2_run_config.json'), load(d / 'e3_summary.json')
        if not cfg or not summary:
            print(f'SKIP {d}: missing e2_run_config.json or e3_summary.json')
            continue
        summary['tcp'] = load(d / 'tcp_analysis' / 'tcp_summary.json')
        runs.append((d, cfg, summary))
    if len(runs) < 2:
        ap.error('need at least two analyzed runs')
    ref = runs[0][1]
    problems = [f'{d.name}: {k} {c.get(k)!r} != {ref.get(k)!r}' for d, c, _ in runs[1:]
                for k in MUST_MATCH if c.get(k) != ref.get(k)]
    if problems and not a.allow_mismatch:
        ap.error('Runs are not comparable:\n  ' + '\n  '.join(problems))
    a.out.mkdir(parents=True, exist_ok=True)
    header = ['run', 'method', 'variant'] + [n for n, _ in METRICS]
    table = []
    for d, cfg, summary in runs:
        row = dict(run=d.name, method=cfg.get('method'), variant=variant(cfg))
        for name, key in METRICS:
            row[name] = scale(name, dig(summary, key))
        table.append(row)
    with (a.out / 'comparison.csv').open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=header)
        w.writeheader()
        w.writerows(table)
    # Transposed markdown: one metric per row reads better for many variants.
    cols = [f"{r['method']} {r['variant']}" for r in table]
    lines = ['| metric | ' + ' | '.join(cols) + ' |', '|---|' + '---|' * len(cols)]
    for name, _ in METRICS:
        lines.append(f'| {name} | ' + ' | '.join(fmt(r[name]) for r in table) + ' |')
    (a.out / 'comparison.md').write_text('\n'.join(lines) + '\n' +
        ('\nWARNING mismatches:\n' + '\n'.join(problems) + '\n' if problems else ''))
    print('\n'.join(lines))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib missing: wrote CSV/Markdown only')
        return
    fig, ax = plt.subplots(figsize=(9, 4.5))
    try:
        # Shade the communication outages of the shared contact plan.
        import e3_analyze
        d0, c0, _ = runs[0]
        e3_analyze.SATS[:] = e3_analyze.satellite_names(c0)
        gaps = e3_analyze.communication_outages(e3_analyze.resolve_trace(c0), c0, 0., float(c0['duration_s']))[0]
        for i, (a0, b0) in enumerate(gaps):
            ax.axvspan(a0 / 60, b0 / 60, color='0.88', zorder=0, label='ring outage' if i == 0 else None)
    except Exception as exc:  # trace not available on this machine
        print(f'no outage shading: {exc}')
    for (d, cfg, _), label in zip(runs, cols):
        series = validation(d)
        if series:
            # Hold the last measured value: no validation runs while waiting.
            ax.plot([t / 60 for t, _ in series], [100 * acc for _, acc in series], label=label,
                    linewidth=1.3, drawstyle='steps-post')
    ax.set(xlabel='Elapsed (min)', ylabel='Validation accuracy (%)', title='Accuracy vs time')
    ax.grid(alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out / 'accuracy_vs_time.png', dpi=160)
    plt.close(fig)
    parts = [('rank_compute_s', 'compute'), ('rank_gate_wait_s', 'contact wait'),
             ('rank_sync_s', 'global sync'), ('rank_intra_sync_s', 'intra-plane sync')]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bottom = [0.] * len(table)
    for key, label in parts:
        vals = [float(r[key] or 0) / 60 for r in table]
        ax.bar(range(len(table)), vals, bottom=bottom, label=label)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_xticks(range(len(table)), cols, rotation=20, ha='right', fontsize=8)
    ax.set(ylabel='Mean per-rank time (min)', title='Where GPU-worker time goes')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out / 'time_breakdown.png', dpi=160)
    plt.close(fig)
    print(f'Wrote {a.out}')


if __name__ == '__main__':
    main()
