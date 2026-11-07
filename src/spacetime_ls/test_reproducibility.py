"""Focused checks: python -m unittest spacetime_ls.test_reproducibility -v."""

import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from spacetime_ls.audit import (REVIEWED_EXPORT_HASHES, check_variants, compare,
                               main as audit_main, save_summary, validate_sources)
from spacetime_ls.postprocess import (FIELDS, identities, interpolate, load_csv,
                                         output_directory, slope, summarize)
from spacetime_ls.study_records import combine_histories, load_history, verify_history


class PostprocessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.csv = Path(self.temp.name)/'convergence.csv'
        self.header = [f'{mode}_{key}' for mode in ('uniform', 'adaptive') for key in FIELDS]
        self.rows = []
        for i in range(8):
            row = []
            for mode, n, scale in (('uniform', 10*4**i, 2.), ('adaptive', 10*1.4**i, 1.)):
                if mode == 'uniform' and i >= 3:
                    row += [float('nan')]*len(FIELDS)
                    continue
                n = int(round(n))
                eta = scale*n**(-1/3)
                em = .1*eta
                ex, exg = np.sqrt(em**2+.9*eta**2), np.sqrt(em**2+eta**2)
                row += [n+10, n, eta, eta*np.sqrt(.8), eta*np.sqrt(.1), eta*np.sqrt(.1),
                        em, ex, exg, eta/ex, eta/exg, exg/ex, .01*em, .001*em, .001*em]
            self.rows.append(row)
        self.write()

    def write(self):
        with self.csv.open('w', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(self.header)
            writer.writerows(self.rows)

    def test_nan_padding_and_calculated_rates(self):
        studies = load_csv(self.csv)
        self.assertEqual(len(studies['uniform']['eta']), 3)
        self.assertEqual(len(studies['adaptive']['eta']), 8)
        summary = summarize(studies)
        for value in summary['slopes'].values():
            self.assertAlmostEqual(value, -1/3)
        self.assertAlmostEqual(summary['comparison']['relative_reduction'], .5)

    def test_reject_partial_or_interior_nan(self):
        self.rows[0][0] = np.nan
        self.write()
        with self.assertRaisesRegex(ValueError, 'nonfinite'):
            load_csv(self.csv)
        self.rows[0][:len(FIELDS)] = [np.nan]*len(FIELDS)
        self.write()
        with self.assertRaisesRegex(ValueError, 'trailing'):
            load_csv(self.csv)

    def test_reject_duplicate_dofs(self):
        self.rows[1][1] = self.rows[0][1]
        self.write()
        with self.assertRaisesRegex(ValueError, 'increasing'):
            load_csv(self.csv)

    def test_reject_missing_columns(self):
        self.header[0] = 'unknown'
        self.write()
        with self.assertRaisesRegex(ValueError, 'Missing columns'):
            load_csv(self.csv)

    def test_reject_nonpositive_norms_and_inconsistent_identity(self):
        self.rows[0][2] = 0
        self.write()
        with self.assertRaisesRegex(ValueError, 'positive norms'):
            load_csv(self.csv)
        self.rows[0][2] = 999
        self.write()
        with self.assertRaisesRegex(ValueError, 'identity failed'):
            load_csv(self.csv)

    def test_interpolation_endpoints_and_no_extrapolation(self):
        x = np.array([10., 100.])
        y = x**(-1/3)
        for target in (10, 25, 100):
            self.assertAlmostEqual(interpolate(x, y, target), target**(-1/3))
        for target in (9, 101):
            with self.assertRaisesRegex(ValueError, 'extrapolation'):
                interpolate(x, y, target)
        with self.assertRaisesRegex(ValueError, 'at least'):
            slope(x, y, 3)

    def test_output_cannot_touch_baseline(self):
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            output_directory(self.csv.parent, [self.csv], ['convergence.csv'])

    def test_csv_only_without_pde_imports_or_study_directories(self):
        # Treat PDE libraries and the entire solver package as unavailable, even
        # when the host test environment happens to have them installed.
        code = '''
import importlib.abc, sys
class Unavailable(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('ngsolve', 'netgen', 'spacetime_ls', 'scipy'):
            raise ModuleNotFoundError('Unavailable for this test: '+fullname)
sys.meta_path.insert(0, Unavailable())
import runpy
script = sys.argv.pop(1)
runpy.run_path(script, run_name='__main__')
assert not any(m.split('.')[0] in ('ngsolve','netgen','spacetime_ls','scipy') for m in sys.modules)
'''
        with tempfile.TemporaryDirectory() as output:
            run = subprocess.run([sys.executable, '-c', code, str(Path(__file__).with_name('postprocess.py')), '--csv', str(self.csv),
                                  '--output', output], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
            self.assertTrue((Path(output)/'convergence_reproduced.pdf').is_file())
            self.assertTrue((Path(output)/'convergence_reproduced.svg').is_file())
            self.assertTrue((Path(output)/'reproduction.json').is_file())


class AuditBookkeepingTests(unittest.TestCase):
    def test_audit_command_needs_no_export_and_uses_both_final_checkpoints(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for mode, level in (('uniform', 4), ('adaptive', 35)):
                checkpoint = root/mode/f'level_{level:03d}/solution.npy'
                checkpoint.parent.mkdir(parents=True)
                checkpoint.touch()  # mocked workers; no FE solve or NumPy checkpoint load
            def study(path):
                return {}, [{'level': 4 if path.name == 'uniform' else 35}]
            def worker(command, **kwargs):
                mode = command[command.index('--_mode')+1]
                rows = self.rows()
                for r in rows:
                    r.update(dict.fromkeys(FIELDS, 1.))
                    r.update(iterations=0, algebraic_relative_residual=1e-12)
                result = dict(mode=mode, level=4 if mode == 'uniform' else 35,
                              status='completed', variants=rows, changes={})
                (root/'audit'/f'.audit-{mode}.json').write_text(json.dumps(result))
            with patch('spacetime_ls.audit.load_records', side_effect=study), \
                    patch('spacetime_ls.audit.subprocess.run', side_effect=worker) as run:
                audit_main(['--results', str(root)])
            self.assertEqual(run.call_count, 2)
            with (root/'audit/audit.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(all(row['audit_status'] == 'completed' for row in rows))
            self.assertFalse((root/'audit/audit.json').exists())
            self.assertFalse(list((root/'audit').glob('.audit-*.json')))
            self.assertFalse((root/'audit.json').exists())
            self.assertFalse((root/'convergence.csv').exists())

    def test_partial_audit_is_labelled_incomplete(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            row = self.rows()[0]
            report = dict(mode='uniform', level=4, status='interrupted', variants=[row])
            save_summary(root, {'uniform': report}, 'interrupted', 'Stopped by user')
            with (root/'audit.csv').open() as stream:
                result = next(csv.DictReader(stream))
            self.assertEqual(result['audit_status'], 'interrupted')
            self.assertEqual(result['audit_error'], 'Stopped by user')
            self.assertEqual(json.loads(result['study_details_json'])['status'], 'interrupted')
            self.assertIn('interrupted', (root/'audit.md').read_text())

    def test_audit_without_evaluations_retains_status_and_provenance(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            save_summary(root, {}, 'running')
            with (root/'audit.csv').open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['record_type'], 'status')
            self.assertEqual(row['audit_status'], 'running')
            self.assertNotIn('eta', row)
            report = dict(mode='uniform', level=4, status='failed', variants=[],
                          provenance={'input_sha256': {'base.vol': 'original mesh hash'}})
            save_summary(root, {'uniform': report}, 'failed', 'No evaluation completed')
            with (root/'audit.csv').open() as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['record_type'], 'study')
            self.assertEqual(json.loads(row['study_details_json'])['provenance'], report['provenance'])
            self.assertNotIn('eta', row)

    def test_only_reviewed_tools_may_be_added_to_old_provenance(self):
        original = {'solver.py': 'solver', 'cli.py': 'cli'}
        self.assertEqual(validate_sources(original, {**original, 'audit.py': 'audit'}), ['audit.py'])
        with self.assertRaisesRegex(ValueError, 'source mismatch'):
            validate_sources(original, {**original, 'solver.py': 'changed'})
        with self.assertRaisesRegex(ValueError, 'Unreviewed'):
            validate_sources(original, {**original, 'other.py': 'new'})

    def test_only_the_exact_reviewed_export_change_is_allowed(self):
        old, new = REVIEWED_EXPORT_HASHES
        self.assertEqual(validate_sources({'figures.py': old}, {'figures.py': new}), [])
        with self.assertRaisesRegex(ValueError, 'source mismatch'):
            validate_sources({'figures.py': old}, {'figures.py': 'unreviewed edit'})

    def test_summary_merges_final_mesh_rows_without_touching_studies(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline = root/'convergence.csv'
            baseline.write_text('keep unchanged')
            reports = {}
            for mode in ('uniform', 'adaptive'):
                rows = self.rows()
                for r in rows:
                    r.update(dict.fromkeys(FIELDS, 1.))
                    r.update(iterations=4 if r['variant'] == 'C' else None,
                             algebraic_relative_residual=1e-12)
                reports[mode] = dict(mode=mode, level=35 if mode == 'adaptive' else 4,
                                     status='completed', variants=rows, changes={},
                                     provenance={'study_metadata': {'config': {'tolerance': 1e-10}},
                                                 'study_inputs_sha256': {'base.vol': 'mesh hash'}},
                                     started='2026-01-01T00:00:00+00:00', total_elapsed_seconds=123.)
            save_summary(root, reports, 'completed')
            with (root/'audit.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 6)
            self.assertEqual([r['variant'] for r in rows], ['A', 'B', 'C']*2)
            self.assertEqual(rows[-1]['level'], '35')
            self.assertEqual(rows[0]['volume_order'], '12')
            for row in rows:
                expected = {key: value for key, value in reports[row['mode']].items() if key != 'variants'}
                self.assertEqual(json.loads(row['study_details_json']), expected)
                self.assertEqual(row['record_type'], 'evaluation')
                self.assertEqual(row['audit_status'], 'completed')
            self.assertEqual(baseline.read_text(), 'keep unchanged')
            self.assertFalse((root/'audit.json').exists())
            self.assertTrue((root/'audit.md').is_file())

    def rows(self):
        common = dict(N_total=20, N_free=12, mesh_sha256='mesh',
                      assembly_quadrature=dict(volume=12, initial=4, absorbing=16),
                      reference_cache_key='reference', state_table_cache_key='table',
                      reference_state_bound=.001, solution_sha256='original')
        rows = [dict(common, variant=v, solve_occurred=v == 'C',
                     solver_tolerance=1e-12 if v == 'C' else 1e-10,
                     evaluation_quadrature=dict(volume=12 if v == 'A' else 16))
                for v in ('A', 'B', 'C')]
        rows[2]['solution_sha256'] = 'new'
        return rows

    def test_valid_bookkeeping(self):
        check_variants(self.rows())

    def test_detect_changed_assembly_reference_mesh_or_solution(self):
        for row, key in ((2, 'assembly_quadrature'), (1, 'reference_cache_key'),
                         (2, 'mesh_sha256'), (1, 'solution_sha256'), (1, 'evaluation_quadrature')):
            rows = self.rows()
            rows[row][key] = 'changed'
            with self.assertRaises(ValueError):
                check_variants(rows)

    def test_ratio_vs_percentage_points(self):
        before = dict.fromkeys(FIELDS, 1.)
        after = {**before, 'eta_over_e_X': 1.0001}
        change = compare(before, after)['eta_over_e_X']
        self.assertAlmostEqual(change['delta'], .0001)
        self.assertAlmostEqual(change['percentage_point_change'], .01)
        self.assertAlmostEqual(change['relative_change'], .0001)

    def test_original_records_and_detect_tampering(self):
        root = Path(__file__).resolve().parents[2]/'results'
        studies = load_csv(root/'convergence.csv')
        history = load_history(root/'history.csv')
        public = json.loads((root/'metadata.json').read_text())
        verify_history(history['uniform'], public['studies']['uniform'], studies['uniform'])
        bad = copy.deepcopy(history['uniform'])
        bad['eta'][0] *= 1.1
        with self.assertRaisesRegex(ValueError, 'History/convergence mismatch'):
            verify_history(bad, public['studies']['uniform'], studies['uniform'])

    def test_history_combination_preserves_original_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            expected = []
            for mode, count in (('uniform', 2), ('adaptive', 3)):
                (root/mode).mkdir()
                with (root/mode/'history.csv').open('w', newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(['level', 'eta', 'iterations'])
                    for level in range(count):
                        row = [str(level), '0.12345678901234567', str(level+1)]
                        writer.writerow(row)
                        expected.append([mode, *row])
            combine_histories({mode:root/mode for mode in ('uniform','adaptive')}, root/'history.csv')
            with (root/'history.csv').open() as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[0], ['mode','level','eta','iterations'])
            self.assertEqual(rows[1:], expected)


if __name__ == '__main__':
    unittest.main()
