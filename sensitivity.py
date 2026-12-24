"""Exploratory sensitivity to Morlet bandwidth and Gaussian derivative at K=21."""
from pathlib import Path
import numpy as np
import pandas as pd
import hifd as h
from benchmark import run

METHODS = ['cmor0.5-1.0','cmor3.0-1.0','gaus2']
if __name__ == '__main__':
    Path('runs').mkdir(exist_ok=True)
    records = h.build_dataset()
    h.validate_dataset(records)
    q = np.stack([r['mqv'] for r in records])
    a = np.stack([np.linalg.norm(r['acc'],axis=0) for r in records])
    y = np.array([int(r['is_fall']) for r in records])
    subjects = [r['subject'] for r in records]
    rows = []
    for f, subs in enumerate(h.subject_folds(records)):
        for seed in range(3):
            for m in METHODS:
                rows.extend(run(f,np.isin(subjects,subs),y,q,a,m,21,seed,['OCSVM','SVC','Trees']))
    df = pd.DataFrame(rows)
    df.to_csv('sensitivity.csv',index=False)
    print(df.groupby(['model','transform']).f1.mean())
