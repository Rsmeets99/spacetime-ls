"""Check the installed package: python -m spacetime_ls.check_installation."""

import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(name,'1')

from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import ngsolve as ng
    import numpy as np
    from scipy.integrate import solve_ivp
    from spacetime_ls.adaptivity import mark, residuals
    from spacetime_ls.io import Config
    from spacetime_ls.mesh import audit, make_mesh, refine
    from spacetime_ls.problem import load_problem
    from spacetime_ls.solver import System

    for package in ('ngsolve','netgen-mesher','numpy','scipy','matplotlib'):
        print(f'{package}: {version(package)}')
    trajectory=solve_ivp(lambda t,y:-y,(0.,1.),[1.],rtol=1e-10,atol=1e-12)
    if not trajectory.success or abs(trajectory.y[0,-1]-np.exp(-1))>1e-8:
        raise RuntimeError('SciPy integration check failed')
    config=Config(maxh=.5,threads=2)
    problem=load_problem(config.problem,config.alpha,config.reference)
    class Progress:
        def message(self,text):print(text)
    ng.SetNumThreads(config.threads)
    with ng.TaskManager():
        mesh=make_mesh(problem,config.maxh)
        system=System(mesh,problem,config.quadrature)
        for level in range(2):
            owners=audit(mesh,problem)
            system.assemble();system.setup()
            solution,_=system.solve(config.tolerance,config.maxiter,Progress())
            indicators,norms=residuals(mesh,solution,problem,config.quadrature,owners,
                                       volume_residual=system.volume_residual())
            if not 0<norms['eta']<1.076:raise RuntimeError('Finite-element solve check failed')
            print(f'Native FE solve: {system.fes.ndof} total DoFs, eta={norms["eta"]:.6f}')
            if level==0:refine(mesh,mark(indicators,config.theta))
    with TemporaryDirectory(prefix='spacetime-install-') as directory:
        path=Path(directory)/'check.pdf'
        fig,ax=plt.subplots();ax.plot([0,1],[0,1]);fig.savefig(path);plt.close(fig)
        if not path.read_bytes().startswith(b'%PDF'):raise RuntimeError('Matplotlib PDF check failed')
    print('Installation check passed.')


if __name__=='__main__':main()
