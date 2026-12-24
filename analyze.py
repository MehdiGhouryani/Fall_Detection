"""Validate every row and compare paired F1 scores at the fold level."""
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ['model','transform','K','seed','fold']
MODELS = ['AE','OCSVM','SVC','Trees']
METHODS = ['stft','cmor1.5-1.0','mexh']
K = [1,2,3,5,10,21]
METRICS = ['f1','recall','specificity','precision','balanced_acc','accuracy','auroc','auprc']


def validate(d):
    expected = pd.MultiIndex.from_product([MODELS,METHODS,K,range(3),range(7)],names=KEY)
    if not d.set_index(KEY).index.sort_values().equals(expected.sort_values()):
        raise ValueError('Missing, unexpected or duplicate run')
    if not np.isfinite(d[METRICS+['threshold']]).all().all() or not d[METRICS].apply(lambda x:x.between(0,1)).all().all():
        raise ValueError('Invalid metric or threshold')
    counts = d[['TP','FN','FP','TN']]
    if (counts<0).any().any() or (counts%1!=0).any().any():
        raise ValueError('Invalid counts')
    pos,neg = d.TP+d.FN,d.TN+d.FP
    sizes = pd.DataFrame(dict(pos=pos,neg=neg,fold=d.fold)).drop_duplicates()
    if len(sizes)!=7 or (sizes.pos.sum(),sizes.neg.sum())!=(104,245):
        raise ValueError('Unexpected fold composition')
    rec,spec,prec = d.TP/pos,d.TN/neg,d.TP/(d.TP+d.FP).clip(lower=1)
    ref = dict(f1=2*d.TP/(2*d.TP+d.FP+d.FN),recall=rec,specificity=spec,
               precision=prec,accuracy=(d.TP+d.TN)/(pos+neg),balanced_acc=(rec+spec)/2)
    for metric,values in ref.items():
        np.testing.assert_allclose(d[metric],values,atol=1e-10,rtol=0)


def contrasts(d):
    # Pair within the same test fold, averaging over K and seed first.
    means = d.groupby(['model','transform','fold']).f1.mean().unstack()
    signs = np.array(list(product([-1,1],repeat=7)))
    bootstrap = np.random.default_rng(42).integers(0,7,(50000,7))
    rows = []
    comparisons = [(('AE',m),('AE','stft')) for m in METHODS[1:]]
    comparisons += [((m,'stft'),('AE','stft')) for m in MODELS[1:]]
    comparisons += [(('SVC',m),('SVC','stft')) for m in METHODS[1:]]
    comparisons += [(('Trees','stft'),('SVC','stft'))]
    for a,b in comparisons:
        delta = 100*(means.loc[a]-means.loc[b]).to_numpy()
        lo,hi = np.percentile(delta[bootstrap].mean(axis=1),[2.5,97.5])
        p = (abs(signs@delta) >= abs(delta.sum())-1e-10).mean()
        rows.append(dict(candidate='/'.join(a),reference='/'.join(b),delta_pp=delta.mean(),
                         low=lo,high=hi,wins=(delta>1e-10).sum(),p=p,
                         **{f'fold_{i}':v for i,v in enumerate(delta)}))
    out = pd.DataFrame(rows).sort_values('p')
    out['p_holm'] = (out.p*np.arange(len(out),0,-1)).cummax().clip(upper=1)
    return out.sort_index()


if __name__ == '__main__':
    d = pd.read_csv('expanded.csv')
    validate(d)
    old = pd.read_csv('results.csv').set_index(KEY).sort_index()
    matched = d.set_index(KEY).loc[old.index,old.columns]
    print('Maximum absolute difference from pilot:', (matched-old).abs().max().max())
    out = Path('analysis')
    out.mkdir(exist_ok=True)
    for name,keys in [('summary',KEY[:2]),('by_k',KEY[:3]),('by_seed',KEY[:2]+['seed'])]:
        table = d.groupby(keys)[METRICS].mean()*100
        table.to_csv(out/f'{name}.csv',float_format='%.6f')
        if name=='summary':
            print(table.round(3).to_string())
    paired = contrasts(d)
    paired.to_csv(out/'paired.csv',index=False,float_format='%.8f')
    print(paired.iloc[:,:7].round(4).to_string())
