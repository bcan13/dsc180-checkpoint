"""Validate exported DSMLP evidence and regenerate the report's NA-RFM tables.

Uses only the standard library; no GPU, weights, downloads, or experiment rerun.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
NAMES = dict(unconditional='Unconditional', conditional='Conditional', cfg2='CFG ($w=2$)',
             na_only='NA only', rfm_only='RFM only', na_rfm='NA-RFM')
METRICS = ['accuracy', 'classifier_feature_fd', 'seconds_per_image',
           'nearest_fit_pixel_median', 'within_digit_pixel_variance', 'nfe']


def validate(folder):
    evidence = json.loads((folder / 'evaluation.json').read_text())
    protocol = evidence['protocol']
    if json.loads((folder / 'evaluation_protocol.json').read_text()) != protocol:
        raise ValueError('Evaluation protocol files disagree.')
    fitting = json.loads((folder / 'fit_metrics.json').read_text())
    if fitting['model_sha256'] != protocol['model_sha256']:
        raise ValueError('Fitting and evaluation used different checkpoints.')
    expected = {(method, seed) for method in NAMES for seed in protocol['seeds']}
    actual = [(r['method'], r['seed']) for r in evidence['results']]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError('Missing or duplicated method/seed results.')
    with (folder / 'summary.csv').open(newline='') as stream:
        csv_summary = {row['method']: row for row in csv.DictReader(stream)}
    summaries = []
    for method in NAMES:
        rows = [r for r in evidence['results'] if r['method'] == method]
        summary = dict(method=method)
        for row in rows:
            saved = json.loads((folder / f'{method}_seed{row["seed"]}.json').read_text())
            if row != saved or row['n_images'] != protocol['n_eval']:
                raise ValueError('Aggregate and per-seed evidence disagree.')
            if not math.isclose(row['accuracy'], statistics.mean(row['accuracy_per_class']), abs_tol=1e-8):
                raise ValueError('Reported macro accuracy disagrees with per-class values.')
            if not math.isclose(row['sampling_seconds'] / row['n_images'], row['seconds_per_image'], abs_tol=1e-10):
                raise ValueError('Timing units disagree.')
        saved_summary = next(r for r in evidence['summary'] if r['method'] == method)
        if saved_summary['n_seeds'] != len(rows):
            raise ValueError('Summary seed count disagrees.')
        for metric in METRICS:
            values = [r[metric] for r in rows]
            if not all(math.isfinite(v) and v >= 0 for v in values):
                raise ValueError('Nonfinite or negative metric.')
            summary[metric + '_mean'] = statistics.mean(values)
            summary[metric + '_sd'] = statistics.stdev(values) if len(values) > 1 else 0.
            for suffix in ['_mean', '_sd']:
                key = metric + suffix
                for recorded in [saved_summary[key], float(csv_summary[method][key])]:
                    if not math.isclose(summary[key], recorded, rel_tol=1e-8, abs_tol=1e-10):
                        raise ValueError(f'Summary mismatch: {method} {key}')
        summaries.append(summary)
    return evidence, summaries


def tables(summaries):
    main = [r'\begin{center}', r'\begin{tabular}{lrrrr}\toprule',
            r'Method & Accuracy (\%) & Feature FD & ms/image & NFE\\\midrule']
    diagnostics = [r'\begin{center}', r'\begin{tabular}{lrr}\toprule',
                   r'Method & Median nearest-fit distance & Within-request variance\\\midrule']
    def pm(row, metric, scale=1., digits=2):
        return f'${row[metric + "_mean"] * scale:.{digits}f} \\pm {row[metric + "_sd"] * scale:.{digits}f}$'
    for row in summaries:
        name = NAMES[row['method']]
        main.append(' & '.join([name, pm(row, 'accuracy', 100), pm(row, 'classifier_feature_fd'),
                               pm(row, 'seconds_per_image', 1000, 3), f'{row["nfe_mean"]:.0f}']) + r'\\')
        diagnostics.append(' & '.join([name, pm(row, 'nearest_fit_pixel_median'),
                                      pm(row, 'within_digit_pixel_variance', digits=4)]) + r'\\')
    for rows in [main, diagnostics]:
        rows += [r'\bottomrule\end{tabular}', r'\end{center}']
    return '\n'.join(main) + '\n', '\n'.join(diagnostics) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results/na_rfm_mnist')
    parser.add_argument('--report', type=Path, default=ROOT / 'report')
    parser.add_argument('--check', action='store_true', help='Validate evidence and check existing report tables without editing.')
    args = parser.parse_args()
    evidence, summaries = validate(args.results)
    generated = tables(summaries)
    for name, text in zip(['na_rfm_results.tex', 'na_rfm_diagnostics.tex'], generated):
        path = args.report / name
        if args.check:
            if path.read_text() != '% Generated by scripts/summarize_na_rfm.py; do not edit values manually.\n' + text:
                raise ValueError(f'Report table is stale: {path}')
        else:
            args.report.mkdir(parents=True, exist_ok=True)
            path.write_text('% Generated by scripts/summarize_na_rfm.py; do not edit values manually.\n' + text)
    print(f'Validated {len(evidence["results"])} evaluations across {len(evidence["protocol"]["seeds"])} seeds.')


if __name__ == '__main__':
    main()
