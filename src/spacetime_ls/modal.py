"""Matched transverse Neumann modes for the heated-channel reference."""

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq


def quadrature(bounds, order):
    z, w = leggauss(order)
    return (np.concatenate([(a+b)/2+(b-a)*z/2 for a, b in zip(bounds, bounds[1:])]),
            np.concatenate([(b-a)*w/2 for a, b in zip(bounds, bounds[1:])]))


def propagate(w, length, k, z, flux):
    angle, impedance = w*length/np.sqrt(k), w*np.sqrt(k)
    c, s = np.cos(angle), np.sin(angle)
    return c*z+s*flux/impedance, -impedance*s*z+c*flux


def spatial_values(eigenvalues, states, bounds, conductivities, points):
    """Return mode values and weighted derivatives; points may be an array."""
    points = np.asarray(points).reshape(-1)
    region = np.minimum(np.searchsorted(bounds[1:-1], points, side='right'), 2)
    start = states[:, region, :]
    z, flux = start[:, :, 0].copy(), start[:, :, 1].copy()
    active = eigenvalues > 0
    k = np.asarray(conductivities)[region]
    z[active], flux[active] = propagate(np.sqrt(eigenvalues[active])[:, None],
                                       points-np.asarray(bounds)[region], k,
                                       z[active], flux[active])
    return z, flux


def modes(bounds, k, count, tolerance, projection_order):
    """Fine sign scan, a repeated finer scan, and an independent zero count."""
    def terminal(w):
        z, f = (np.ones_like(w), np.zeros_like(w))
        for a, b, coefficient in zip(bounds, bounds[1:], k):
            z, f = propagate(w, b-a, coefficient, z, f)
        return f

    optical_length = sum((b-a)/np.sqrt(c) for a, b, c in zip(bounds, bounds[1:], k))
    needed = count-1
    def scan(divisions):
        step = np.pi/(optical_length*divisions)
        ws = np.arange(1e-8, (needed+8)*np.pi/optical_length, step)
        vals = terminal(ws)
        indices = np.flatnonzero(vals[:-1]*vals[1:] < 0)
        roots = [brentq(terminal, ws[i], ws[i+1], xtol=tolerance, rtol=1e-14) for i in indices[:needed]]
        if len(roots) != needed:
            raise ValueError('Insufficient eigenvalue brackets')
        return np.array(roots)

    roots = scan(64)
    refined = scan(128)
    if not np.allclose(roots, refined, rtol=1e-12, atol=5*tolerance):
        raise ValueError('Eigenvalue scan is not stable under doubled resolution')
    eigenvalues = np.r_[0., roots**2]
    states = np.zeros((count, 3, 2))
    for i, lam in enumerate(eigenvalues):
        z, f = (1., 0.)
        for j, (a, b, coefficient) in enumerate(zip(bounds, bounds[1:], k)):
            states[i, j] = z, f
            if lam:
                z, f = propagate(np.sqrt(lam), b-a, coefficient, z, f)
    x, weights = quadrature(bounds, projection_order)
    values, _ = spatial_values(eigenvalues, states, bounds, k, x)
    norm = np.sqrt((values**2)@weights)
    states /= norm[:, None, None]
    values /= norm[:, None]
    orthogonality = float(np.max(abs((values*weights)@values.T-np.eye(count))))
    # Neumann mode m has m interior zeros.
    zeros = []
    for lam, state in zip(eigenvalues, states):
        locations = []
        if lam:
            for a, b, coefficient, (z, f) in zip(bounds, bounds[1:], k, state):
                phase = np.arctan2(f/(np.sqrt(lam*coefficient)), z)
                for n in range(-2, count*4+4):
                    root = a+(phase+np.pi/2+n*np.pi)*np.sqrt(coefficient/lam)
                    if max(1e-9, a-1e-9) < root < min(1-1e-9, b+1e-9):
                        locations.append(root)
        zeros.append(len(np.unique(np.round(locations, 8))))
    if zeros != list(range(count)) or orthogonality > 2e-9:
        raise ValueError(f'Eigenfunction verification failed: zeros={zeros}, orthogonality={orthogonality}')
    return eigenvalues, states, dict(orthogonality=orthogonality, sturm_zeros=zeros,
                                    scan_difference=float(np.max(abs(roots-refined), initial=0)))


