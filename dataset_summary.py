"""Summary of the development datasets (size, class counts, imbalance ratio, missingness) -> dsum.pkl."""
import pickle
import pandas as pd
from data import DATASETS, FULLNAME

rows = []
for ds in ["UHD", "HF", "MI", "SPT", "SPTF", "STL"]:
    X, y = DATASETS[ds]()
    pos, neg = int(y.sum()), int((1 - y).sum())
    rows.append(dict(ds=ds, name=FULLNAME[ds], n=len(y), D=X.shape[1], pos=pos, neg=neg,
                     ir=max(pos, neg) / min(pos, neg), miss=100 * X.isna().values.mean()))
pickle.dump(dict(dsum=pd.DataFrame(rows)), open("/home/claude/exp/dsum.pkl", "wb"))
print(pd.DataFrame(rows))
