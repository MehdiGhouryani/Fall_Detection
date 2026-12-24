"""Rebuild the two-panel figure from aggregate CSVs."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from analyze import K

plt.rcParams.update({'svg.hashsalt':'hifd','svg.fonttype':'none','font.family':'DejaVu Sans'})
d = pd.read_csv('analysis/by_k.csv')
fig,axes = plt.subplots(1,2,figsize=(11,4.8),sharey=True)
for ax, title, curves in zip(axes, ['A   Same classifier (CNN-AE)','B   Same transform (STFT)'],[
    [('AE','stft','STFT'),('AE','cmor1.5-1.0','Complex Morlet'),('AE','mexh','Mexican Hat')],
    [('AE','stft','CNN-AE'),('OCSVM','stft','One-Class SVM'),('SVC','stft','SVC*'),('Trees','stft','Extra Trees*')]]):
    for (model,method,name),color,marker in zip(curves,['#173957','#008579','#ba4b15','#734899'],'os^D'):
        rows = d[(d.model==model)&(d['transform']==method)].sort_values('K')
        assert list(rows.K)==K
        ax.plot(range(len(K)),rows.f1,label=name,color=color,marker=marker,linewidth=2,markersize=5)
    ax.set_xticks(range(len(K)),K)
    ax.set_xlabel('Training falls (K)')
    ax.set_title(title,loc='left',fontweight='bold',pad=14)
    ax.spines[['right','top','left']].set_visible(False)
    ax.grid(axis='y',alpha=.25)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.2),ncol=2,frameon=False,fontsize=9)
axes[0].set_ylabel('Mean F1 (%)')
axes[0].set_ylim(top=100)
fig.subplots_adjust(bottom=.32,top=.89,left=.08,right=.98,wspace=.11)
fig.text(.08,.035,'Each point averages 7 folds × 3 seeds.  * Also trained on non-falls.  K excludes 20 calibration falls.',fontsize=10)
fig.savefig('analysis/f1.svg',metadata={'Date':None})
