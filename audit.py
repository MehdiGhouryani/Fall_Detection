"""Write a reproducible split manifest without distributing sensor readings."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import hifd as h
from experiment import split
from analyze import K

if __name__ == '__main__':
    records = h.build_dataset()
    h.validate_dataset(records)
    names = np.array([r['subject']+'/'+r['case_name'] for r in records])
    if len(set(names)) != len(records):
        raise ValueError('Duplicate subject/activity')
    y = np.array([int(r['is_fall']) for r in records])
    subjects = np.array([r['subject'] for r in records])
    out = Path('analysis')
    out.mkdir(exist_ok=True)
    digest = hashlib.sha256()
    for r in records:
        category, stem = h.CASE_TO_FILE[r['case']]
        path = Path(h.DATA_ROOT)/r['subject']/category/(stem+'.mat')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    print('SHA256 of ordered binary MAT digests:',digest.hexdigest())
    rows = []
    seen = np.zeros(len(records),int)
    for fold,people in enumerate(h.subject_folds(records)):
        test = np.isin(subjects,people)
        seen += test
        for k in K:
            for seed in range(3):
                tr,cal = split(y,test,fold,k,seed)
                used = np.r_[tr,cal]
                assert len(np.unique(used))==k+20 and y[used].all()
                assert not test[used].any()
                rows.append(dict(fold=fold,K=k,seed=seed,test_subjects=' '.join(people),
                                 train=' '.join(names[tr]),calibration=' '.join(names[cal]),
                                 nonfall_train=int(sum(~test & (y==0)))))
    assert (seen==1).all()
    pd.DataFrame(rows).to_csv(out/'splits.csv',index=False)
