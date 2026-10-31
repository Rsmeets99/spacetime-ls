"""Final checkpoint temperature and signed reference difference in one GIF."""

from contextlib import chdir
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
import ngsolve as ng
import numpy as np

from .io import load_solution, records
from .mesh import fingerprint, refine, spaces
from .problem import load_problem


def checkpoint_field(study, row, meta):
    """Replay saved refinements without assembly or a solve."""
    if hashlib.sha256((study/'base.vol').read_bytes()).hexdigest()!=meta['initial_mesh_sha256']:
        raise ValueError('Base mesh checksum mismatch')
    with chdir(study):
        mesh=ng.Mesh('base.vol')
    for level in range(row['level']):
        marked=np.load(study/f'level_{level:03d}/marked.npy',allow_pickle=False)
        refine(mesh,marked,uniform=meta['mode']=='uniform')
    if fingerprint(mesh)!=row['mesh_sha256']:
        raise ValueError('Replayed mesh differs from the checkpoint')
    solution=ng.GridFunction(spaces(mesh))
    solution.vec.FV().NumPy()[:]=load_solution(study/f"level_{row['level']:03d}/solution.npy",row)
    return mesh,solution


def animate(study,output):
    study=Path(study);output=Path(output);started=perf_counter()
    meta=json.loads((study/'metadata.json').read_text());row=records(study)[-1]
    config=meta['config'];problem=load_problem(config['problem'],config['alpha'],config['reference'])
    ng.SetNumThreads(config['threads'])
    times=np.linspace(0,problem.final_time,61);axis=np.linspace(0,1,101)
    xx,yy=np.meshgrid(axis,axis);values=[];references=[]
    ref=None
    if problem.name=='heated_channel':
        from .heated_reference import reference
        ref=reference(problem.reference_settings)
    with ng.TaskManager():
        mesh,solution=checkpoint_field(study,row,meta)
        for t in times:
            points=mesh(xx.ravel(),yy.ravel(),np.full(xx.size,t))
            if np.any(points['nr']<0):raise ValueError('Animation samples outside the mesh')
            values.append(np.asarray(solution.components[0](points)).reshape(xx.shape))
            references.append(ref.temperature(axis,axis,t) if ref else problem.exact(xx,yy,t)[0])
    values=np.array(values);references=np.array(references);difference=values-references
    if not np.all(np.isfinite(values)) or not np.all(np.isfinite(references)):
        raise ValueError('Nonfinite animation values')
    low=min(0.,float(values.min()));high=max(1. if ref else 0.,float(values.max()),1e-15)
    delta=max(float(abs(difference).max()),1e-15)
    fig,axes=plt.subplots(1,2,figsize=(9.5,4.9),layout='constrained')
    field_label='temperature' if ref else 'v'
    labels=(f"{meta['mode'].title()} FE {field_label}",'FE − numerical reference' if ref else 'FE − exact solution')
    images=[]
    for ax,table,limits,label in zip(axes,(values,difference),
            (dict(vmin=low,vmax=high,cmap='viridis'),dict(vmin=-delta,vmax=delta,cmap='RdBu_r')),labels):
        images.append(ax.imshow(table[0],extent=(0,1,0,1),origin='lower',**limits))
        for x in problem.x_interfaces:ax.axvline(x,color='.4',ls='--',lw=.7)
        for y in problem.y_interfaces:ax.axhline(y,color='.4',ls=':',lw=.7)
        ax.set(title=label,xlabel='x',ylabel='y');fig.colorbar(images[-1],ax=ax,shrink=.8)
    title=fig.suptitle('')
    temporary=output.with_name('.comparison.tmp.gif')
    try:
        with PillowWriter(fps=10).saving(fig,str(temporary),dpi=100) as writer:
            for i,t in enumerate(times):
                images[0].set_data(values[i]);images[1].set_data(difference[i])
                text=f't = {t:.3f}'
                if ref:
                    from .problems.heated_channel import connector
                    s=problem.reference_settings;kc=connector(t,s)
                    text+=f'; heat enters from right\nk_c={kc:.4f}, a k_c={(s.a_initial+s.a_slope*t)*kc:.4f}'
                title.set_text(text);writer.grab_frame()
                if i%10==0 or i==len(times)-1:
                    print(f'GIF frame {i+1}/{len(times)} total_elapsed={perf_counter()-started:.1f}s',flush=True)
        temporary.replace(output)
    finally:
        plt.close(fig);temporary.unlink(missing_ok=True)
    info=dict(study=meta['mode'],level=row['level'],frames=len(times),resolution=len(axis),
              scale='Fixed linear scales across all frames; no clipping',
              numerical_range=[float(values.min()),float(values.max())],
              reference_range=[float(references.min()),float(references.max())],
              difference_range=[float(difference.min()),float(difference.max())])
    if ref:info.update(reference_cache_key=ref.key,reference_parameters=vars(ref.settings),reference_checks=ref.report)
    return info
