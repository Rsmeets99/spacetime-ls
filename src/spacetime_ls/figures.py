"""Convergence CSV and Matplotlib PDF/SVG from one or two completed studies."""

import csv
from dataclasses import asdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

from .io import COLUMNS, Config, public_runtime, validate_output, write_json
from .errors import ERROR_COLUMNS, DEFINITIONS
from .study_records import combine_histories

STYLES={'uniform':('#0072b2','-','o'),'adaptive':('#d55e00','--','s')}
CONVERGENCE_COLUMNS=('N_total','N_free','eta','eta_volume','eta_initial','eta_absorbing',*ERROR_COLUMNS)


def load_study(path,mode):
    meta=json.loads((path/'metadata.json').read_text())
    config=Config(**meta['config'])
    validate_output(path,mode=mode,problem=config.problem)
    status=json.loads((path/'status.json').read_text())
    if meta['mode']!=mode:raise ValueError(f'Expected a {mode} study')
    rows=np.atleast_1d(np.genfromtxt(path/'history.csv',names=True,delimiter=','))
    if rows.dtype.names!=COLUMNS:
        raise ValueError(f'{mode}: history.csv has an outdated schema; rerun this study with --overwrite')
    if not len(rows):raise ValueError(f'{mode}: no completed data')
    for key in ('level','N_free','N_total','eta','E_M','e_X','e_X_G'):
        if not np.all(np.isfinite(rows[key])):raise ValueError(f'{mode}: invalid {key}')
    if (not np.array_equal(rows['level'],np.arange(len(rows))) or np.any(np.diff(rows['N_free'])<=0)
            or np.any(rows['N_free']<=0) or np.any(rows['N_total']<rows['N_free']) or np.any(rows['eta']<0)):
        raise ValueError(f'{mode}: invalid completed-level sequence')
    if rows[-1]['N_total']<config.target_dofs:
        print(f"Warning: {mode} reached {int(rows[-1]['N_total']):,} total DoFs; target "
              f"{config.target_dofs:,} was not reached ({status['status']}). Plotting completed levels.",flush=True)
    elif status['status']!='target_reached':
        print(f"Warning: {mode} status is {status['status']}; plotting completed levels.",flush=True)
    return meta,status,rows


def export(uniform=None,adaptive=None,output=Path('results'),*,gif=False):
    output=Path(output);studies={};paths={}
    for mode,supplied in (('uniform',uniform),('adaptive',adaptive)):
        path=Path(supplied) if supplied is not None else output/mode
        if not path.exists():
            if supplied is not None:raise ValueError(f'Missing {mode} study: {path}')
            continue
        if supplied is None and not any(path.glob('level_*/record.json')):
            continue
        studies[mode]=load_study(path,mode);paths[mode]=path
    if not studies:raise ValueError('No completed uniform or adaptive study found')
    first=next(iter(studies.values()))[0]
    for meta,_,_ in studies.values():
        for key in ('physical','initial_mesh_sha256','quadrature'):
            if meta[key]!=first[key]:raise ValueError(f'Studies differ: {key}')
        for key in ('versions','source_sha256'):
            if meta[key]!=first[key]:print(f'Warning: studies differ in {key}; retaining both records.',flush=True)
    validate_output(output,problem=first['config']['problem'])
    for path in paths.values():
        if output.resolve()==path.resolve() or path.resolve() in output.resolve().parents:
            raise ValueError('Figure output must not be inside a study directory')
    selected='adaptive' if 'adaptive' in studies else 'uniform'
    if gif:
        level=int(studies[selected][2][-1]['level'])
        if not (paths[selected]/f'level_{level:03d}/solution.npy').is_file():
            raise ValueError(f'Final {selected} solution has no checkpoint; rerun that study '
                             'with --overwrite --checkpoints to make a GIF')
    output.mkdir(parents=True,exist_ok=True)
    combine_histories(paths, output/'history.csv')
    end=max(float(rows['N_free'][-1]) for _,_,rows in studies.values())
    start=min(float(rows['N_free'][0]) for _,_,rows in studies.values())
    positive=np.concatenate([rows['eta'][rows['eta']>0] for _,_,rows in studies.values()])
    height=.85*float(positive.min()) if len(positive) else 0.
    guide=[(start,height*(end/start)**(1/3)),(end,height)]
    with (output/'convergence.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.writer(stream)
        writer.writerow([f'{mode}_{key}' for mode in studies for key in CONVERGENCE_COLUMNS]+['reference_N_free','reference_eta'])
        for i in range(max(2,max(len(rows) for _,_,rows in studies.values()))):
            row=[format(rows[i][key],'.17g') if i<len(rows) else 'nan'
                 for _,_,rows in studies.values() for key in CONVERGENCE_COLUMNS]
            writer.writerow(row+([format(v,'.17g') for v in guide[i]] if i<2 else ['nan','nan']))
    fig,ax=plt.subplots(figsize=(5.6,3.6),layout='constrained')
    for mode,(_,_,rows) in studies.items():
        color,line,marker=STYLES[mode]
        eta=np.where(rows['eta']>0,rows['eta'],np.nan) if len(positive) else rows['eta']
        ax.plot(rows['N_free'],eta,color=color,ls=line,marker=marker,mfc='none',ms=4,label=mode.title())
    if len(positive):ax.plot(*np.array(guide).T,color='.4',ls=':',label=r'$N^{-1/3}$')
    ax.set(xlabel='free DoFs',ylabel=r'error estimator $\eta$',xscale='log',yscale='log' if len(positive) else 'linear')
    low,high=ax.get_xlim();ticks=LogLocator(base=10,subs=(1,2,5)).tick_values(low,high)
    ticks=ticks[(ticks>=low)&(ticks<=high)];ticks=ticks[::max(1,int(np.ceil(len(ticks)/6)))]
    ax.set_xticks(ticks,labels=[format(t,'g') for t in ticks]);ax.xaxis.set_minor_formatter(NullFormatter())
    if len(positive):
        low,high=ax.get_ylim();ticks=LogLocator(base=10,subs=(1,2,5)).tick_values(low,high)
        ticks=ticks[(ticks>=low)&(ticks<=high)]
        ax.set_yticks(ticks,labels=[format(t,'g') for t in ticks]);ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(alpha=.2);ax.legend(frameon=False,loc='lower left',fontsize=8)
    fig.savefig(output/'convergence.pdf',metadata={'CreationDate':None,'ModDate':None})
    with matplotlib.rc_context({'svg.hashsalt':'spacetime-ls'}):
        fig.savefig(output/'convergence.svg',metadata={'Date':None})
    plt.close(fig)
    public=dict(problem=first['config']['problem'],physical=first['physical'],
                quantity='eta = sqrt(weighted volume + initial + absorbing squared residuals) = sqrt(2J)',
                comparison='Free DoFs; N^(-1/3) is an illustrative guide, not a fitted rate',
                errors=DEFINITIONS,studies={})
    for mode,(meta,status,rows) in studies.items():
        public['studies'][mode]=dict(status=status['status'],completed_levels=len(rows),
            final_total_dofs=int(rows[-1]['N_total']),final_free_dofs=int(rows[-1]['N_free']),
            config=asdict(Config(**meta['config'])),solver=meta['solver'],quadrature=meta['quadrature'],
            versions=meta['versions'],source_sha256=meta['source_sha256'],initial_mesh_sha256=meta['initial_mesh_sha256'],
            runtime=public_runtime(meta['runtime']),errors=meta['errors'])
    gif_path=output/'comparison.gif'
    if gif:
        from .animation import animate
        public['animation']=animate(paths[selected],gif_path)
    elif gif_path.exists():
        # A plot-only export may keep the GIF if its completed study is unchanged.
        # Remove stale animations rather than showing a field from a different run.
        try:
            previous=json.loads((output/'metadata.json').read_text(encoding='utf-8'))
        except (OSError,ValueError):
            previous={}
        animation=previous.get('animation',{}) if isinstance(previous,dict) else {}
        if (animation.get('study')==selected
                and previous.get('physical')==public['physical']
                and previous.get('studies',{}).get(selected)==public['studies'][selected]):
            public['animation']=animation
        else:
            gif_path.unlink()
            print('Removed an outdated comparison.gif; use --gif to regenerate it.',flush=True)
    write_json(output/'metadata.json',public)
    print(f'Created {output}/history.csv, convergence.csv, convergence.pdf, convergence.svg and metadata.json'+(' with comparison.gif' if gif else ''),flush=True)
