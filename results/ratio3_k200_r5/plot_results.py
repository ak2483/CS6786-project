"""Regenerate archived figures from CSVs; no checkpoints or GPU required.

Run from the repository root:
    .venv/bin/python results/ratio3_k200_r5/plot_results.py
"""
import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent


def read_rows(name):
    rows = list(csv.DictReader((OUT/name).open()))
    for row in rows:
        for key, value in row.items():
            if value == '':
                row[key] = None
            else:
                try:
                    row[key] = float(value)
                except ValueError:
                    pass
    return rows


def figures(summary,rounds,baselines,old):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names={'pv_forces_independent':'PV independent','cfvr_forces_independent':'CFVR independent',
        'pv_forces_lcmd':'PV + LCMD','cfvr_forces_lcmd':'CFVR + LCMD'}
    colors={'pv_forces_independent':'#3b82b0','pv_forces_lcmd':'#13547d',
            'cfvr_forces_independent':'#d78c36','cfvr_forces_lcmd':'#9a4e0a'}
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for ax,key,oldkey,title,ylabel in zip(axes,
            ['test_energy_meV_atom','test_force_meV_A','cost_ratio3'],
            ['old_energy_meV_atom','old_force_meV_A','old_cost_billions'],
            ['Energy error','Force error','Final labeling cost'],
            ['MAE (meV/atom)','MAE (meV/Å)','Proxy cost (billions)']):
        for i,r in enumerate(summary):
            y=r[key]/1e9 if key=='cost_ratio3' else r[key]
            ax.plot([i-.13,i+.13],[r[oldkey],y],'-',color=colors[r['policy']],lw=2)
            ax.scatter(i-.13,r[oldkey],marker='o',facecolors='white',edgecolors=colors[r['policy']],s=65,zorder=3)
            ax.scatter(i+.13,y,marker='o',color=colors[r['policy']],s=65,zorder=3)
        ax.set_xticks(range(4),[names[r['policy']].replace(' ','\n',1) for r in summary])
        ax.set(title=title,ylabel=ylabel);ax.grid(axis='y',alpha=.2)
    axes[0].plot([],[],'o',mfc='white',mec='#555',label='1:4 · published')
    axes[0].plot([],[],'o',color='#555',label='1:3 · rerun');axes[0].legend(fontsize=9)
    fig.suptitle('r²SCAN held-out test · 200 labels × 5 rounds · 1,200 final labels\n'
        'Lower is better. Single trajectory per policy; costs use different fidelity multipliers.',fontsize=12)
    fig.savefig(OUT/'ratio_comparison.png',dpi=190);fig.savefig(OUT/'ratio_comparison.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),layout='constrained')
    for ax,key,title,ylabel in zip(axes,['test_energy_meV_atom','test_force_meV_A'],
        ['Energy','Forces'],['MAE (meV/atom)','MAE (meV/Å)']):
        for name in names:
            data=[r for r in rounds if r['policy']==name]
            ax.plot([r['cost_ratio3']/1e9 for r in data],[r[key] for r in data],
                'o-',color=colors[name],label=names[name],ms=4)
        for name,marker in [('random_mf','D'),('random_r2scan','s')]:
            r=next(r for r in baselines if r['policy']==name and r['round']==5)
            y=r['energy_meV_atom'] if 'energy' in key else r['force_meV_A']
            ax.scatter(r['cost_ratio3']/1e9,y,marker=marker,s=60,color='#777',
                label=('Random MF' if name=='random_mf' else 'Random HF')+' · repriced reference')
        ax.set(xlabel='Cumulative 1:3 proxy cost (billions)',ylabel=ylabel,title=title)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle('1:3 test learning curves · final random accuracy from Presentation.pdf\n'
        'Random costs reconstructed from deterministic selections; intermediate random accuracy unavailable.',fontsize=11)
    fig.savefig(OUT/'learning_curves.png',dpi=190);fig.savefig(OUT/'learning_curves.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
    for name in names:
        data=[r for r in rounds if r['policy']==name and r['round']<5]
        axes[0].plot([r['round']+1 for r in data],[r['next_batch_hf'] for r in data],
            'o-',color=colors[name],label=names[name])
    axes[0].set(xlabel='Acquisition batch',ylabel='New r²SCAN labels (out of 200)',xticks=range(1,6))
    x=np.arange(4)
    axes[1].bar(x,[r['new_r2scan_labels'] for r in summary],color=[colors[r['policy']] for r in summary])
    for i,r in enumerate(summary):
        axes[1].text(i,r['new_r2scan_labels']+2,str(r['new_r2scan_labels']),ha='center')
        if r['old_new_hf_labels'] is not None:
            axes[1].scatter(i,r['old_new_hf_labels'],marker='D',color='black',s=35)
    axes[1].scatter([],[],marker='D',color='black',label='1:4 count reported in slides')
    axes[1].set(xticks=x,xticklabels=[names[r['policy']].replace(' ','\n',1) for r in summary],
        ylabel='New r²SCAN labels (out of 1,000)',ylim=(0,190))
    axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(axis='y',alpha=.2)
    fig.suptitle('High-fidelity acquisition at 1:3 · excludes the 100 common r²SCAN seed labels')
    fig.savefig(OUT/'fidelity_choices.png',dpi=190);fig.savefig(OUT/'fidelity_choices.pdf');plt.close(fig)

if __name__ == '__main__':
    figures(read_rows('comparison_final.csv'), read_rows('learning_curves.csv'),
            read_rows('random_baselines_repriced.csv'), {})
