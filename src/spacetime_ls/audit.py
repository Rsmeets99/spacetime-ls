"""Quadrature and algebraic sensitivity on saved meshes, without changing studies.

A: saved solution, original quadrature. B: same solution, higher quadrature.
C: tighter solve of the ORIGINAL assembled problem, evaluated as in B.
The original volume residual is integrated directly in all three cases.
"""

import argparse
from contextlib import chdir
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

# Set limits before importing postprocess (which imports NumPy).
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

from .postprocess import FIELDS, MODES, sha256, write_json
from .study_records import read_json, load_records


RATIOS = ('eta_over_e_X', 'eta_over_e_X_G', 'e_X_G_over_e_X')
METRICS = tuple(k for k in FIELDS if k not in ('N_total', 'N_free'))
AUDIT_ADDITIONS = {'audit.py', 'postprocess.py', 'study_records.py', 'test_reproducibility.py'}
# Reviewed publication-only change: export also copies the combined history.
# This is an exact old/new hash pair, not an exemption for arbitrary export edits.
REVIEWED_EXPORT_HASHES = (
    '21f54188ee447e9e0d61252d6e5bb2210d155f1305bcf2a1ecbcf3f20003f715',
    '939a236ec5aa053109069c073a630e75774e275ce0d6f535e0b2cdb1fc6f2d70',
)


def validate_sources(saved, current):
    """Require exact source provenance, with one reviewed publication transition.

    Assembly, solve, refinement and error kernels must match the saved hashes.
    Normal resume still requires the full source map to match exactly.
    """
    for name, digest in saved.items():
        if current.get(name) != digest:
            if name != 'figures.py' or (digest, current.get(name)) != REVIEWED_EXPORT_HASHES:
                raise ValueError('Audit source mismatch: a recorded source file changed')
    added = set(current)-set(saved)
    if added-AUDIT_ADDITIONS:
        raise ValueError(f'Unreviewed source additions: {sorted(added-AUDIT_ADDITIONS)}')
    return sorted(added)


def compare(before, after):
    """Signed/absolute changes, relative fractions, and percentage-point changes."""
    result = {}
    for key in METRICS:
        a, b = before[key], after[key]
        delta = b-a
        result[key] = dict(delta=delta, absolute_change=abs(delta),
                           relative_change=delta/a if a else None)
        if key in RATIOS:
            result[key]['percentage_point_change'] = 100*delta
    return result


def check_variants(rows):
    if [r['variant'] for r in rows] != ['A', 'B', 'C']:
        raise ValueError('Audit must contain exactly A, B, C in order')
    a, b, c = rows
    for key in ('N_total', 'N_free', 'mesh_sha256', 'assembly_quadrature',
                'reference_cache_key', 'state_table_cache_key', 'reference_state_bound'):
        if not a[key] == b[key] == c[key]:
            raise ValueError(f'Audit changed fixed quantity: {key}')
    if a['solution_sha256'] != b['solution_sha256']:
        raise ValueError('B must evaluate the unchanged baseline solution')
    if b['evaluation_quadrature'] != c['evaluation_quadrature']:
        raise ValueError('B and C must use identical evaluation quadrature')
    if a['solve_occurred'] or b['solve_occurred'] or not c['solve_occurred']:
        raise ValueError('Only C may solve')
    if not c['solver_tolerance'] < a['solver_tolerance'] == b['solver_tolerance']:
        raise ValueError('C must tighten the original solver tolerance')


def table(result):
    rows = result['variants']
    if result['status'] != 'completed':
        return (f"# {result['mode'].title()} audit: {result['status']}\n\n"
                f"{len(rows)} evaluations completed. {result.get('error', '')}\n")
    lines = [f"# {result['mode'].title()} sensitivity audit", '',
             f"Saved final level {result['level']}; {rows[0]['N_total']:,} total / "
             f"{rows[0]['N_free']:,} free DoFs. All rows below are NEW evaluations.", '',
             'A: saved solution, original quadrature. B: same solution, higher quadrature. '
             'C: tighter solve of the same assembled problem, higher evaluation quadrature.', '',
             '| Quantity | A | B | C |', '|---|---:|---:|---:|']
    for key in METRICS:
        lines.append('| '+key+' | '+' | '.join(f'{r[key]:.12g}' for r in rows)+' |')
    for key in ('evaluation_quadrature', 'solver_tolerance', 'iterations', 'algebraic_relative_residual'):
        lines.append('| '+key+' | '+' | '.join(str(r[key]) for r in rows)+' |')
    lines += ['', '`iterations = None` means no solve was performed for that evaluation. '
              'Historical iteration counts are retained separately in the CSV.']
    for label, changes in result['changes'].items():
        lines += ['', f'## {label}', '',
                  '| Quantity | Signed change | Absolute change | Relative change (%) | Ratio change (pp) |',
                  '|---|---:|---:|---:|---:|']
        for key, change in changes.items():
            relative = change['relative_change']
            rel = 'undefined' if relative is None else f'{100*relative:.5g}'
            pp = change.get('percentage_point_change')
            lines.append(f"| {key} | {change['delta']:.6g} | {change['absolute_change']:.6g} | "
                         f"{rel} | {pp:.6g} |" if pp is not None else
                         f"| {key} | {change['delta']:.6g} | {change['absolute_change']:.6g} | {rel} | — |")
    lines += ['', 'A ratio change of 0.0001 equals 0.01 percentage points in '
              '100 × (ratio − 1); it is not a 0.01% relative change in that excess.', '',
              'Reference allowance is held fixed and reported separately. These are sensitivity '
              'checks, not interval-certified bounds. A small Euclidean algebraic residual is '
              'not a rigorous energy-error bound. Assembly quadrature is unchanged in C; '
              'this audit does not re-solve a higher-order assembled problem.']
    return '\n'.join(lines)+'\n'


def save_result(root, result):
    """Temporary worker checkpoint; the parent merges it into audit.csv."""
    write_json(root/f'.audit-{result["mode"]}.json', result)


def save_summary(root, studies, status, error=None):
    """One CSV contains measurements, status and complete study provenance.

    Completed audits have six evaluation rows. Nested study details are encoded
    as JSON in a CSV cell; incomplete studies never acquire invented measurements.
    """
    rows = []
    for mode, study in studies.items():
        details = json.dumps({key: value for key, value in study.items() if key != 'variants'},
                             sort_keys=True, allow_nan=False, separators=(',', ':'))
        for variant in study['variants'] or [None]:
            row = dict(record_type='evaluation' if variant is not None else 'study',
                       audit_status=status, audit_error=error, mode=mode,
                       level=study['level'], study_audit_status=study['status'])
            if variant is not None:
                row.update({key: value for key, value in variant.items()
                            if key not in ('evaluation_quadrature', 'assembly_quadrature')})
                row.update({f'{key}_order': value for key, value in variant['evaluation_quadrature'].items()})
                row.update({f'assembly_{key}_order': value for key, value in variant['assembly_quadrature'].items()})
            row['study_details_json'] = details
            rows.append(row)
    if not rows:
        rows.append(dict(record_type='status', audit_status=status, audit_error=error))
    # Replace only this workflow's own outputs, never a study or convergence data.
    target = root/'audit.csv'
    temporary = target.with_suffix('.csv.tmp')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)
    (root/'audit.md').write_text(f'Overall audit status: {status}\n\n'+(f'{error}\n\n' if error else '')+
                                '\n'.join(table(r) for r in studies.values()), encoding='utf-8')


def run_study(args):
    import ngsolve as ng
    import numpy as np
    from spacetime_ls.adaptivity import residuals
    from spacetime_ls.errors import ErrorDiagnostics
    from spacetime_ls.io import Config, computer_specs, load_solution, metadata
    from spacetime_ls.mesh import audit as audit_mesh, fingerprint, refine
    from spacetime_ls.problem import load_problem
    from spacetime_ls.solver import Quadrature, System

    root = args.results
    study = root/args.mode
    saved, records = load_records(study)
    config = Config(**saved['config'])
    current = metadata(config, args.mode)
    for key in ('config', 'mode', 'physical', 'versions', 'quadrature', 'solver'):
        if current[key] != saved[key]:
            raise ValueError(f'Audit provenance mismatch: {key}. Use the recorded code/environment; '
                             'this audit does not bypass provenance checks.')
    additions = validate_sources(saved['source_sha256'], current['source_sha256'])
    level = len(records)-1
    rec = records[level]
    higher = Quadrature(args.volume_order, args.initial_order, args.absorbing_order)
    if any(asdict(higher)[k] <= asdict(config.quadrature)[k] for k in asdict(higher)):
        raise ValueError('Audit residual orders must exceed the historical orders')
    if args.error_order <= config.error_order or not 0 < args.tolerance < config.tolerance:
        raise ValueError('Increase state order and decrease solver tolerance')
    if sha256(study/'base.vol') != saved['initial_mesh_sha256']:
        raise ValueError('Missing or changed original base mesh')
    # Validate the checkpoint before expensive replay. Missing data is never invented.
    values = load_solution(study/f'level_{level:03d}/solution.npy', rec)
    inputs = {p.as_posix(): sha256(p) for p in
              [study/'metadata.json', study/'status.json', study/'history.csv', study/'base.vol',
               study/f'level_{level:03d}/solution.npy']}
    for i in range(level+1):
        p = study/f'level_{i:03d}/record.json'
        inputs[p.as_posix()] = sha256(p)
        if i < level:
            p = study/f'level_{i:03d}/marked.npy'
            inputs[p.as_posix()] = sha256(p)
    output = root/'audit'
    output.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    class Progress:
        def message(self, text):
            print(f'{args.mode} audit elapsed={perf_counter()-started:.1f}s {text}', flush=True)
    progress = Progress()
    reference_dir = Path('local_dev/reference')/saved['errors']['reference']['cache_key']
    cache_before = {p.name: sha256(p) for p in reference_dir.glob('*') if p.is_file()}
    result = dict(mode=args.mode, level=level, status='running',
                  started=datetime.now(timezone.utc).isoformat(), variants=[],
                  provenance=dict(study_inputs_sha256=inputs, study_metadata=saved,
                                  non_numerical_source_additions=additions,
                                  reviewed_source_changes={name: dict(recorded=digest, current=current['source_sha256'][name])
                                      for name, digest in saved['source_sha256'].items()
                                      if current['source_sha256'][name] != digest},
                                  audit_source_sha256={p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')},
                                  computer=computer_specs(config.threads)),
                  reconstruction='Original base mesh and marked arrays replayed; all coarse matrices '
                    'and the final original problem reassembled. A/B load the original final solution. '
                    'C is a new tighter solve, never an original-run record.',
                  reference_cache_available_before=bool(cache_before))
    try:
        result['provenance']['git_commit'] = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        result['provenance']['git_commit'] = None
    save_result(output, result)
    try:
        ng.SetNumThreads(config.threads)
        problem = load_problem(config.problem, config.alpha, config.reference)
        progress.message('validating fixed reference and interpolation table')
        errors = ErrorDiagnostics(problem, config.error_order, config.threads)
        if errors.metadata != saved['errors']:
            raise ValueError('Reference diagnostics/table differ from historical metadata')
        cache_fixed = {p.name: sha256(p) for p in reference_dir.glob('*') if p.is_file()}
        result['reference_cache_recomputed'] = cache_before != cache_fixed
        result['reference_files_sha256'] = cache_fixed
        with ng.TaskManager():
            with chdir(study):
                mesh = ng.Mesh('base.vol')
            system = System(mesh, problem, config.quadrature, uniform=args.mode == 'uniform')
            for i, old in enumerate(records[:level+1]):
                system.fes.Update()
                if (system.fes.ndof, system.fes.FreeDofs().NumSet(), mesh.ne, fingerprint(mesh)) != (
                        old['N_total'], old['N_free'], old['tetrahedra'], old['mesh_sha256']):
                    raise ValueError(f'Replayed mesh differs at level {i}')
                progress.message(f'rebuild original operator level={i} N_total={system.fes.ndof}')
                system.assemble(rhs=i == level)
                system.setup()
                if i < level:
                    marked = np.load(study/f'level_{i:03d}/marked.npy', allow_pickle=False)
                    if marked.ndim != 1 or len(marked) != old['marked'] or len(np.unique(marked)) != len(marked):
                        raise ValueError('Invalid saved marking array')
                    refine(mesh, marked, uniform=args.mode == 'uniform')
            progress.message('checking final topology and boundary ownership')
            owners = audit_mesh(mesh, problem)
            system.solution.vec.FV().NumPy()[:] = values
            del values
            free = ng.Projector(system.fes.FreeDofs(), True)
            def algebraic_residual():
                rhs = system.f.vec.CreateVector()
                rhs.data = free * system.f.vec
                rhs_norm = ng.Norm(rhs)
                rhs.data = free * (system.a.mat*system.solution.vec-system.f.vec)
                return float(ng.Norm(rhs)/rhs_norm)

            for variant, quadrature, order in (('A', config.quadrature, config.error_order),
                                                ('B', higher, args.error_order),
                                                ('C', higher, args.error_order)):
                tick = perf_counter()
                solve = {}
                if variant == 'C':
                    progress.message(f'C tightening solve tolerance={args.tolerance:g}')
                    _, solve = system.solve(args.tolerance, config.maxiter, progress)
                progress.message(f'{variant} direct residual integration {asdict(quadrature)}')
                # Crucial: do NOT call system.volume_residual(), whose original
                # cached moments would invalidate a higher-order quadrature check.
                _, norms = residuals(mesh, system.solution, problem, quadrature, owners)
                errors.order = order  # same reference object/table in A, B and C
                progress.message(f'{variant} weighted state error order={order}')
                norms.update(errors.evaluate(mesh, system.solution, norms, progress))
                import hashlib
                row = dict(variant=variant, N_total=rec['N_total'], N_free=rec['N_free'],
                           mesh_sha256=rec['mesh_sha256'],
                           solution_sha256=hashlib.sha256(system.solution.vec.FV().NumPy().tobytes()).hexdigest(),
                           assembly_quadrature=asdict(config.quadrature),
                           evaluation_quadrature={**asdict(quadrature), 'state': order},
                           solver_tolerance=args.tolerance if variant == 'C' else config.tolerance,
                           solve_occurred=variant == 'C', iterations=solve.get('iterations'),
                           historical_iterations=rec['iterations'],
                           algebraic_relative_residual=algebraic_residual(),
                           reference_cache_key=errors.metadata['reference']['cache_key'],
                           state_table_cache_key=errors.metadata['reference']['state_tabulation']['cache_key'],
                           elapsed_seconds=perf_counter()-tick,
                           **{key: norms[key] for key in METRICS})
                if variant == 'A':
                    # Direct integration at the original order must reproduce the
                    # moment-based historical diagnostics before interpreting B/C.
                    for key in METRICS:
                        if not np.isclose(row[key], rec[key], rtol=2e-8, atol=2e-12):
                            raise ValueError(f'A does not reproduce historical {key}: {row[key]} vs {rec[key]}')
                    result['A_minus_recorded'] = compare(rec, row)
                result['variants'].append(row)
                save_result(output, result)
                progress.message(f'{variant} eta={row["eta"]:.12g} E_M={row["E_M"]:.12g}')
        check_variants(result['variants'])
        for path, digest in inputs.items():
            if sha256(path) != digest:
                raise ValueError(f'Historical input changed during audit: {path}')
        if {p.name: sha256(p) for p in reference_dir.glob('*') if p.is_file()} != cache_fixed:
            raise ValueError('Reference cache changed during comparisons')
        a, b, c = result['variants']
        result['changes'] = {'B minus A (quadrature)': compare(a, b),
                             'C minus B (algebraic)': compare(b, c)}
        result['status'] = 'completed'
    except BaseException as error:
        result['status'] = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result['total_elapsed_seconds'] = perf_counter()-started
        save_result(output, result)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('results'))
    p.add_argument('--_mode', dest='mode', choices=MODES, help=argparse.SUPPRESS)
    p.add_argument('--volume-order', type=int, default=16)
    p.add_argument('--initial-order', type=int, default=6)
    p.add_argument('--absorbing-order', type=int, default=24)
    p.add_argument('--error-order', type=int, default=12)
    p.add_argument('--tolerance', type=float, default=1e-12)
    args = p.parse_args(argv)
    try:
        if args.mode is None:
            # Read study records directly: export need not have run yet.
            for mode in MODES:
                _, records = load_records(args.results/mode)
                path = args.results/mode/f'level_{records[-1]["level"]:03d}/solution.npy'
                if not path.is_file():
                    raise ValueError(f'Missing final {mode} checkpoint; run that study with --checkpoints')
            reports = {}
            status = 'running'
            failure = None
            output = args.results/'audit'
            output.mkdir(parents=True, exist_ok=True)
            save_summary(output, reports, status)
            # Separate processes release the large mesh/multigrid allocation.
            try:
                for mode in MODES:
                    temporary = output/f'.audit-{mode}.json'
                    temporary.unlink(missing_ok=True)
                    command = [sys.executable, '-m', 'spacetime_ls.audit', '--_mode', mode,
                               '--results', str(args.results)]
                    for key in ('volume_order', 'initial_order', 'absorbing_order', 'error_order', 'tolerance'):
                        command += ['--'+key.replace('_', '-'), str(getattr(args, key))]
                    try:
                        subprocess.run(command, check=True, stderr=subprocess.PIPE, text=True)
                    except subprocess.CalledProcessError as error:
                        raise RuntimeError(f'{mode} audit failed: {error.stderr.strip()}') from error
                    finally:
                        if temporary.is_file():
                            reports[mode] = read_json(temporary)
                            temporary.unlink()
                        save_summary(output, reports, status)
                if not all(reports.get(m, {}).get('status') == 'completed' for m in MODES):
                    raise ValueError('The final-mesh audit is incomplete')
                status = 'completed'
            except BaseException as error:
                status = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
                failure = f'{type(error).__name__}: {error}'
                raise
            finally:
                save_summary(output, reports, status, failure)
            print(f'Wrote {output}/audit.csv and audit.md', flush=True)
        else:
            run_study(args)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        p.exit(2, f'{p.prog}: {error}\n')
    except KeyboardInterrupt:
        p.exit(130, f'Audit interrupted; completed evaluations remain in {args.results}/audit/.\n')


if __name__ == '__main__':
    main()
