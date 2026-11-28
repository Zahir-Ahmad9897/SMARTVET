"""Build the vet labelling sheet (CSV + image folder) for gold sign/view labels, and read it back.

Sample is stratified by class x region so 300-500 images cover every sign.  The vet fills
one column per sign with present / absent / na and confirms region and diagnosis.
"""
import shutil
from pathlib import Path
import numpy as np, pandas as pd

def build_sheet(df, sign_names, out_dir, n=400, seed=42):
    out = Path(out_dir); (out / "images").mkdir(parents=True, exist_ok=True)
    k = df.groupby(["disease", "region"]).id.transform("size")
    w = 1 / k                                                   # rare strata get more weight
    pick = df.sample(n=min(n, len(df)), weights=w, random_state=seed)
    rows = []
    from tqdm.auto import tqdm
    for _, r in tqdm(pick.iterrows(), total=len(pick), desc="vet pack"):
        name = f"{r.id}.jpg"; shutil.copy(r.path, out / "images" / name)
        row = {"image": name, "model_region": r.region, "vet_region": "", "vet_diagnosis": "", "vet_quality": ""}
        row.update({s: "" for s in sign_names}); row["comment"] = ""; rows.append(row)
    sheet = pd.DataFrame(rows); sheet.to_csv(out / "vet_sheet.csv", index=False)
    (out / "README.txt").write_text(
        "For each image fill: vet_region (eye/mouth/muzzle/body/leg/hoof/other), vet_diagnosis (FMD/LSD/Healthy/other/unsure),\n"
        "vet_quality (good/fair/poor), and each sign column with present / absent / na (na = this part is not visible).\n")
    return sheet

MAP = {"present": 1, "absent": 0, "na": 2}

def read_sheet(path, sign_names):
    s = pd.read_csv(path).fillna("")
    bad = [(i, c) for c in sign_names for i, v in s[c].str.strip().str.lower().items() if v and v not in MAP]
    if bad: raise ValueError(f"invalid entries (row, column): {bad[:10]}")
    Y = np.stack([s[c].str.strip().str.lower().map(MAP).fillna(-1).astype(int).values for c in sign_names], 1)
    s["id"] = s.image.str.replace(".jpg", "", regex=False)
    return s, Y
