"""Combine study histories and validate the distributed numerical records."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .postprocess import FIELDS, MODES, identities, load_csv


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def combine_histories(studies, output):
    """Copy all recorded columns verbatim, adding a refinement-mode column."""
    if not studies or set(studies)-set(MODES):
        raise ValueError('Expected a uniform and/or adaptive study')
    output = Path(output)
    columns, combined = None, []
    for mode in MODES:
        if mode not in studies:
            continue
        source = Path(studies[mode])/'history.csv'
        if output.resolve() == source.resolve():
            raise ValueError('Combined history must not overwrite a study history')
        with source.open(encoding='utf-8', newline='') as stream:
            reader = csv.reader(stream)
            header = next(reader)
            if 'mode' in header or len(set(header)) != len(header):
                raise ValueError('Invalid study history columns')
            if columns is not None and header != columns:
                raise ValueError('Study history schemas differ')
            columns = header
            for row in reader:
                if len(row) != len(columns):
                    raise ValueError('Incomplete study history row')
                combined.append([mode, *row])
    temporary = output.with_suffix('.csv.tmp')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['mode', *columns])
        writer.writerows(combined)
    temporary.replace(output)


def load_history(path):
    """Read the public history without opening either local study directory."""
    with Path(path).open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        required = {'mode', 'level', *FIELDS, 'iterations', 'level_seconds',
                    'tetrahedra', 'algebraic_relative_residual'}
        if len(columns) != len(set(columns)) or not required.issubset(columns):
            raise ValueError('Missing or duplicated combined-history columns')
        grouped = {}
        for row in reader:
            if row['mode'] not in MODES or None in row or None in row.values():
                raise ValueError('Invalid combined-history row')
            grouped.setdefault(row['mode'], []).append(row)
    return {mode: {key: np.array([float(row[key]) for row in rows])
                   for key in columns if key != 'mode'} for mode, rows in grouped.items()}


def verify_history(rows, public, combined):
    """Check a published history against the convergence table and metadata."""
    count = len(rows['level'])
    if count != public['completed_levels'] or count != len(combined['eta']):
        raise ValueError('Completed level count disagrees with exported data')
    if not np.array_equal(rows['level'], np.arange(count)):
        raise ValueError('History levels must be consecutive')
    for key in FIELDS:
        if not np.allclose(rows[key], combined[key], rtol=2e-14, atol=0):
            raise ValueError(f'History/convergence mismatch: {key}')
    for key in ('iterations', 'level_seconds', 'tetrahedra', 'algebraic_relative_residual'):
        if not np.isfinite(rows[key]).all() or (rows[key] < 0).any():
            raise ValueError(f'Invalid history values: {key}')
    if (rows['N_total'][-1] != public['final_total_dofs'] or
            rows['N_free'][-1] != public['final_free_dofs']):
        raise ValueError('Final DoFs disagree with metadata')
    identities(rows)


def load_records(directory):
    """Validate a study without needing an export or its large checkpoint arrays."""
    directory = Path(directory)
    meta, status = (read_json(directory/name) for name in ('metadata.json', 'status.json'))
    records = [read_json(p) for p in sorted(directory.glob('level_*/record.json'))]
    history = np.atleast_1d(np.genfromtxt(directory/'history.csv', names=True, delimiter=','))
    count = len(records)
    if (not count or len(history) != count or
            [r['level'] for r in records] != list(range(count))):
        raise ValueError(f'{directory.name}: incomplete/nonconsecutive original records')
    if status['completed_levels'] != count:
        raise ValueError('Completed level count disagrees with metadata/status')
    if status['status'] == 'running':
        raise ValueError('Stop the study before reading its completed records')
    for i, row in enumerate(records):
        for key in history.dtype.names:
            value = row.get(key)
            expected = np.nan if value is None else value
            if not np.isclose(history[i][key], expected, rtol=2e-14, atol=0, equal_nan=True):
                raise ValueError(f'{directory.name}: level {i}, history/{key} mismatch')
    for name in ('N_total', 'N_free', 'eta', 'E_M', 'e_X', 'e_X_G'):
        if not np.isfinite(history[name]).all() or (history[name] <= 0).any():
            raise ValueError(f'Invalid study history: {name}')
    if (np.diff(history['N_free']) <= 0).any() or status['last_total_dofs'] != records[-1]['N_total']:
        raise ValueError('Invalid completed DoF sequence')
    identities({key: history[key] for key in FIELDS})
    return meta, records


def verify(root=Path('results')):
    """Check the current exported records against one another."""
    root = Path(root)
    combined = load_csv(root/'convergence.csv')
    public = read_json(root/'metadata.json')
    history = load_history(root/'history.csv')
    report = {}
    for mode in MODES:
        rows, meta = history[mode], public['studies'][mode]
        verify_history(rows, meta, combined[mode])
        report[mode] = dict(completed_levels=len(rows['level']),
                            final_total_dofs=int(rows['N_total'][-1]),
                            final_free_dofs=int(rows['N_free'][-1]),
                            final_iterations=int(rows['iterations'][-1]),
                            total_session_seconds=meta['runtime']['total_elapsed_seconds'],
                            summed_level_seconds=float(rows['level_seconds'].sum()))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    try:
        result = verify()
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, KeyError) as error:
        p.exit(2, f'{p.prog}: {error}\n')


if __name__ == '__main__':
    main()
