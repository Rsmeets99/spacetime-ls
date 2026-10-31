"""Cached materialwise cubic state values for inexpensive error quadrature.

The original modal reference still supplies PDE checks and GIFs. This table is
only an evaluator for the weighted state error; its L2 discrepancy is measured
independently and added to the reference-error allowance.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import __version__ as scipy_version
from scipy.interpolate import make_interp_spline
from scipy.ndimage import map_coordinates

from .modal import quadrature, spatial_values


class ReferenceValues:
    def __init__(self, reference):
        self.settings = reference.settings
        identity = f'{reference.key}:{np.__version__}:{scipy_version}'
        digest = hashlib.sha256(identity.encode()+Path(__file__).read_bytes()).hexdigest()
        # Keep paths short on Windows; validate the full fingerprint in metadata.
        arrays = reference.cache / 'state_values.npz'
        report = arrays.with_suffix('.json')
        saved = json.loads(report.read_text(encoding='utf-8')) if report.exists() else None
        if not arrays.exists() or saved is None or saved.get('cache_key') != digest:
            self.blocks = self._build(reference, spacing=0.0125)
            checks = [self._check(reference, n) for n in (12, 18)]
            self.report = dict(
                method='Materialwise tensor cubic interpolation; all reference modes retained',
                cache_key=digest, maximum_spacing=0.0125,
                grid_shapes=[[n-2 for n in c.shape[1:]] for _, _, c in self.blocks],
                checks=checks,
                state_error_allowance=2*max(c['weighted_L2_difference'] for c in checks),
                allowance_description='Twice the larger independently integrated L2(M) discrepancy; '
                    'a numerical allowance, not an interval-certified bound',
            )
            data = {f'{key}{i}': value for i, block in enumerate(self.blocks)
                    for key, value in zip(('origin', 'step', 'coefficients'), block)}
            temporary = arrays.with_suffix('.tmp.npz')
            np.savez(temporary, **data)
            temporary.replace(arrays)
            temporary = report.with_suffix('.tmp')
            temporary.write_text(json.dumps(self.report, indent=2)+'\n', encoding='utf-8')
            temporary.replace(report)
        else:
            with np.load(arrays) as data:
                self.blocks = [tuple(data[f'{key}{i}'] for key in ('origin', 'step', 'coefficients'))
                               for i in range(9)]
            self.report = saved
        for _, _, coefficients in self.blocks:
            coefficients.flags.writeable = False

    def _build(self, reference, spacing):
        s = self.settings
        xb, yb = (0., *s.x_interfaces, 1.), (0., *s.y_interfaces, 1.)
        d = reference.data
        blocks = []
        for x0, x1 in zip(xb, xb[1:]):
            for y0, y1 in zip(yb, yb[1:]):
                axes = [np.linspace(lo, hi, max(4, int(np.ceil((hi-lo)/spacing))+1))
                        for lo, hi in ((0., s.final_time), (x0, x1), (y0, y1))]
                times, x, y = axes
                Y, F = spatial_values(d['nu'], d['ystates'], d['yb'], d['ky'], y)
                values = []
                for t in times:
                    u = reference.modal_values(x, t)
                    values.append(np.stack((u[:, :, 0]@Y, -u[:, :, 1]@Y, -u[:, :, 2]@F), axis=-1))
                coefficients = np.array(values)
                for axis, grid in enumerate(axes):
                    spline = make_interp_spline(grid, coefficients, axis=axis)
                    # Express the same not-a-knot spline on uniform extended knots.
                    # Its endpoint derivatives fix the two extra coefficients.
                    step = grid[1]-grid[0]
                    knots = np.r_[grid[0]+step*np.arange(-3, 0), grid,
                                  grid[-1]+step*np.arange(1, 4)]
                    uniform = make_interp_spline(grid, coefficients, axis=axis, t=knots,
                        bc_type=([(1, spline(grid[0], nu=1))], [(1, spline(grid[-1], nu=1))]))
                    coefficients = np.moveaxis(uniform.c, 0, axis)
                blocks.append((np.array([g[0] for g in axes]),
                               np.array([g[1]-g[0] for g in axes]),
                               np.ascontiguousarray(np.moveaxis(coefficients, -1, 0))))
        return blocks

    def state(self, x, y, t):
        x, y, t = np.broadcast_arrays(x, y, t)
        output = np.empty(x.shape+(3,))
        region = (3*np.searchsorted(self.settings.x_interfaces, x)
                  + np.searchsorted(self.settings.y_interfaces, y))
        for index in np.unique(region):
            chosen = region == index
            origin, step, coefficients = self.blocks[index]
            coordinates = (np.vstack((t[chosen], x[chosen], y[chosen]))-origin[:, None])/step[:, None]+1
            # Already B-spline coefficients: never prefilter them again. The
            # compiled interpolation releases the GIL, so batches can use threads.
            output[chosen] = np.column_stack([
                map_coordinates(c, coordinates, order=3, prefilter=False, mode='nearest')
                for c in coefficients])
        return output

    def _check(self, reference, order):
        """Independent tensor Gauss integration, not interpolation-node sampling."""
        s, d = self.settings, reference.data
        x, wx = quadrature(d['xedges'], order)
        y, wy = quadrature(d['yb'], max(256, 2*s.modes))
        # Keep only valid time segments for nondefault physical parameters.
        bounds = sorted(set([0., s.final_time]+[float(t) for t in
            (s.heating_duration, s.opening_start, s.opening_start+s.opening_duration)
            if 0 < t < s.final_time]))
        times, wt = quadrature(bounds, order)
        Y, F = spatial_values(d['nu'], d['ystates'], d['yb'], d['ky'], y)
        xx, yy = np.meshgrid(x, y, indexing='ij')
        weights = wx[:, None]*wy[None, :]
        from .problems.heated_channel import coefficients
        integral = 0.
        peak = np.zeros(3)
        for t, w in zip(times, wt):
            u = reference.modal_values(x, t)
            original = np.stack((u[:, :, 0]@Y, -u[:, :, 1]@Y, -u[:, :, 2]@F), axis=-1)
            difference = self.state(xx, yy, t)-original
            mass = coefficients(xx, yy, t, s)[0]
            integral += w*float(np.sum(weights*sum(mass[i]*difference[:, :, i]**2 for i in range(3))))
            peak = np.maximum(peak, np.max(abs(difference), axis=(0, 1)))
        return dict(x_gauss_points_per_reference_element=order,
                    time_gauss_points_per_segment=order, y_gauss_points_per_material=max(256, 2*s.modes),
                    weighted_L2_difference=float(np.sqrt(integral)), maximum_component_difference=peak.tolist())
