"""Reproduce figures and numerical statements from the combined CSV only.

Run from the repository root: python src/spacetime_ls/postprocess.py
This module deliberately does not import spacetime_ls, SciPy, NGSolve or Netgen.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


MODES = ('uniform', 'adaptive')
FIELDS = ('N_total', 'N_free', 'eta', 'eta_volume', 'eta_initial', 'eta_absorbing',
          'E_M', 'e_X', 'e_X_G', 'eta_over_e_X', 'eta_over_e_X_G', 'e_X_G_over_e_X',
          'reference_state_bound', 'e_X_reference_uncertainty', 'e_X_G_reference_uncertainty')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def output_directory(output, inputs, names):
    output = Path(output).resolve()
    protected = {Path(source).resolve() for source in inputs}
    if any((output/name).resolve() in protected for name in names):
        raise ValueError('Output must not overwrite input files')
    output.mkdir(parents=True, exist_ok=True)
    return output


def identities(rows):
    """Return relative defects, rejecting inconsistent recorded norms/ratios."""
    eta2 = rows['eta'] ** 2
    pairs = {
        'residual_decomposition': (eta2, sum(rows[k] ** 2 for k in
                                  ('eta_volume', 'eta_initial', 'eta_absorbing'))),
        'X_identity': (rows['e_X'] ** 2, rows['E_M'] ** 2 + rows['eta_volume'] ** 2
                       + rows['eta_initial'] ** 2),
        'X_G_identity': (rows['e_X_G'] ** 2, rows['E_M'] ** 2 + eta2),
        'X_G_minus_X': (rows['e_X_G'] ** 2, rows['e_X'] ** 2 + rows['eta_absorbing'] ** 2),
        'eta_over_e_X': (rows['eta_over_e_X'], rows['eta'] / rows['e_X']),
        'eta_over_e_X_G': (rows['eta_over_e_X_G'], rows['eta'] / rows['e_X_G']),
        'e_X_G_over_e_X': (rows['e_X_G_over_e_X'], rows['e_X_G'] / rows['e_X']),
    }
    defects = {name: float(np.max(abs(a-b) / np.maximum(abs(a), abs(b))))
               for name, (a, b) in pairs.items()}
    if max(defects.values()) > 1e-10:
        raise ValueError(f'Residual/graph-error identity failed: {defects}')
    return defects


def load_csv(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        names = next(csv.reader(stream))
    if len(names) != len(set(names)):
        raise ValueError('Duplicate CSV column names')
    required = {f'{mode}_{key}' for mode in MODES for key in FIELDS}
    if not required.issubset(names):
        raise ValueError(f'Missing columns: {sorted(required-set(names))}')
    data = np.atleast_1d(np.genfromtxt(path, delimiter=',', names=True))
    studies = {}
    for mode in MODES:
        block = np.column_stack([data[f'{mode}_{key}'] for key in FIELDS])
        padding = np.isnan(block).all(axis=1)
        count = int((~padding).sum())
        if not count or not np.array_equal(padding, np.arange(len(block)) >= count):
            raise ValueError(f'{mode}: only trailing all-NaN padding is allowed')
        block = block[:count]
        if not np.isfinite(block).all() or (block < 0).any():
            raise ValueError(f'{mode}: nonfinite or negative data within completed levels')
        rows = dict(zip(FIELDS, block.T))
        for name in ('N_total', 'N_free'):
            n = rows[name]
            if (n <= 0).any() or (n != np.floor(n)).any() or (np.diff(n) <= 0).any():
                raise ValueError(f'{mode}: {name} must be positive, integral and strictly increasing')
        if (rows['N_free'] > rows['N_total']).any():
            raise ValueError(f'{mode}: free DoFs exceed total DoFs')
        if any((rows[name] <= 0).any() for name in ('eta', 'e_X', 'e_X_G')):
            raise ValueError(f'{mode}: log fits and effectivities require positive norms')
        identities(rows)
        studies[mode] = rows
    return studies


def slope(x, y, count):
    if len(x) < count or count < 2:
        raise ValueError(f'Need at least {count} completed levels for the requested fit')
    return float(np.polyfit(np.log(x[-count:]), np.log(y[-count:]), 1)[0])


def interpolate(x, y, target):
    if not x[0] <= target <= x[-1]:
        raise ValueError('Adaptive endpoint is outside the uniform range; extrapolation is forbidden')
    return float(np.exp(np.interp(np.log(target), np.log(x), np.log(y))))


def summarize(studies, metadata=None):
    uniform, adaptive = (studies[k] for k in MODES)
    target = float(adaptive['N_free'][-1])
    estimate = interpolate(uniform['N_free'], uniform['eta'], target)
    summary = dict(
        slopes=dict(uniform_last_three=slope(uniform['N_free'], uniform['eta'], 3),
                    adaptive_last_eight=slope(adaptive['N_free'], adaptive['eta'], 8),
                    adaptive_final_interval=slope(adaptive['N_free'], adaptive['eta'], 2)),
        comparison=dict(free_dofs=int(target), uniform_eta_log_interpolated=estimate,
                        adaptive_eta=float(adaptive['eta'][-1]),
                        relative_reduction=1-float(adaptive['eta'][-1])/estimate),
        studies={},
    )
    for mode, rows in studies.items():
        final = {key: float(value[-1]) for key, value in rows.items()}
        entry = dict(completed_levels=len(rows['eta']), final=final,
                     identity_relative_defects=identities(rows),
                     fit_free_dof_range=[int(rows['N_free'][-(3 if mode == 'uniform' else 8)]),
                                         int(rows['N_free'][-1])])
        if metadata is not None:
            recorded = metadata['studies'][mode]
            for name, value in (('completed_levels', len(rows['eta'])),
                                ('final_total_dofs', final['N_total']),
                                ('final_free_dofs', final['N_free'])):
                if recorded[name] != value:
                    raise ValueError(f'{mode}: metadata disagrees with CSV: {name}')
            entry['runtime'] = recorded['runtime']
            entry['reference'] = recorded['errors']['reference']
        summary['studies'][mode] = entry
    return summary


def plot(studies, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter

    fig, ax = plt.subplots(figsize=(5.6, 3.6), layout='constrained')
    for mode, color, line, marker in (('uniform', '#0072b2', '-', 'o'),
                                      ('adaptive', '#d55e00', '--', 's')):
        rows = studies[mode]
        ax.plot(rows['N_free'], rows['eta'], color=color, ls=line, marker=marker,
                mfc='none', ms=4, label=mode.title())
    start = min(r['N_free'][0] for r in studies.values())
    end = max(r['N_free'][-1] for r in studies.values())
    height = .85*min(r['eta'].min() for r in studies.values())
    ax.plot([start, end], [height*(end/start)**(1/3), height], color='.4',
            ls=':', label=r'$N^{-1/3}$')
    ax.set(xlabel='free DoFs', ylabel=r'error estimator $\eta$', xscale='log', yscale='log')
    for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        low, high = limits
        ticks = LogLocator(base=10, subs=(1, 2, 5)).tick_values(low, high)
        ticks = ticks[(ticks >= low) & (ticks <= high)]
        if axis is ax.xaxis:
            ticks = ticks[::max(1, int(np.ceil(len(ticks)/6)))]
        axis.set_ticks(ticks, labels=[format(t, 'g') for t in ticks])
        axis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=.2)
    ax.legend(frameon=False, loc='lower left', fontsize=8)
    fig.savefig(output/'convergence_reproduced.pdf', metadata={'CreationDate': None, 'ModDate': None})
    with matplotlib.rc_context({'svg.hashsalt': 'spacetime-ls'}):
        fig.savefig(output/'convergence_reproduced.svg', metadata={'Date': None})
    plt.close(fig)


def report(summary):
    lines = ['# CSV reproduction', '', 'All numbers below are computed from the supplied CSV.', '',
             '| Log–log slope | Value |', '|---|---:|']
    lines += [f'| {key} | {value:.9f} |' for key, value in summary['slopes'].items()]
    c = summary['comparison']
    lines += ['', f"At {c['free_dofs']:,} free DoFs, the log–log interpolated uniform estimator is "
              f"{c['uniform_eta_log_interpolated']:.10g}; the adaptive reduction is "
              f"{100*c['relative_reduction']:.6f}%. No extrapolation was used.", '',
              '| Final quantity | Uniform | Adaptive |', '|---|---:|---:|']
    for key in FIELDS:
        values = [summary['studies'][m]['final'][key] for m in MODES]
        lines.append(f'| {key} | {values[0]:.12g} | {values[1]:.12g} |')
    lines += ['', 'Residual decomposition, graph-error identities and all three ratios passed.',
              'Graph errors use the numerical reference. Its allowance excludes FE quadrature '
              'and algebraic error and is not interval-certified.']
    return '\n'.join(lines) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv', type=Path, default=Path('results/convergence.csv'))
    p.add_argument('--metadata', type=Path, help='Optional combined metadata; the CSV alone suffices')
    p.add_argument('--output', type=Path, default=Path('results/reproduction'))
    args = p.parse_args(argv)
    try:
        studies = load_csv(args.csv)
        meta = json.loads(args.metadata.read_text(encoding='utf-8')) if args.metadata else None
        result = summarize(studies, meta)
        inputs = [args.csv] + ([args.metadata] if args.metadata else [])
        result['input_sha256'] = {path.name: sha256(path) for path in inputs}
        result['tool_sha256'] = sha256(__file__)
        output = output_directory(args.output, inputs, ('convergence_reproduced.pdf',
                                  'convergence_reproduced.svg', 'reproduction.json', 'reproduction.md'))
        plot(studies, output)
        write_json(output/'reproduction.json', result)
        (output/'reproduction.md').write_text(report(result), encoding='utf-8')
        print(report(result))
        print(f'Wrote figures and summary to {args.output}')
    except (OSError, ValueError, KeyError) as error:
        p.exit(2, f'{p.prog}: {error}\n')


if __name__ == '__main__':
    main()
