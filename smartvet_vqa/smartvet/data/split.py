"""Group-aware, stratified internal split. External sources are test-only."""
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from ..config import SEED

def group_split(df: pd.DataFrame, val_frac=0.12, test_frac=0.12, seed=SEED) -> pd.DataFrame:
    df = df.copy()
    k_test = round(1 / test_frac)
    sgk = StratifiedGroupKFold(n_splits=k_test, shuffle=True, random_state=seed)
    trv, te = next(sgk.split(df, df.disease, df.dup_group))
    df["split"] = "train"; df.loc[df.index[te], "split"] = "test"
    rest = df.iloc[trv]
    k_val = round((1 - test_frac) / val_frac)
    sgk2 = StratifiedGroupKFold(n_splits=k_val, shuffle=True, random_state=seed + 1)
    _, va = next(sgk2.split(rest, rest.disease, rest.dup_group))
    df.loc[rest.index[va], "split"] = "val"
    assert df.groupby("dup_group").split.nunique().max() == 1, "group crosses splits"
    return df
