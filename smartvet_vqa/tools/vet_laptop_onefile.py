"""One-file copy of the round-2 laptop vet page, to send to the vet (no web link, no push).

Reads _local/outputs/vet_laptop_r2/vet.html + blind_map.csv + img/.
Photo ids are replaced by neutral ids (r2_0001 ...) so names like rf_lsdv cannot show the class,
and every photo is put inside the HTML file. Output: _local/outputs/vet_laptop_r2/vet_round2.html

The vet opens the file in Chrome on a laptop, answers, and presses Download (vet_answers.csv).
Before `vet_laptop.py apply --round 2`, map the ids back:
    python tools/vet_laptop_onefile.py unmap --answers <vet_answers.csv>
"""
import base64, json, re, sys
from pathlib import Path
import pandas as pd

D = Path(__file__).resolve().parents[1] / "_local/outputs/vet_laptop_r2"


def build():
    html = (D / "vet.html").read_text(encoding="utf-8")
    M = pd.read_csv(D / "blind_map.csv")
    to_blind = dict(zip(M.id, M.blind_id))
    m = re.search(r"IDS=(\[[^\]]*\])", html)
    ids = json.loads(m.group(1))
    assert set(ids) == set(to_blind), "blind_map.csv does not match the page"
    blind = [to_blind[i] for i in ids]  # same order as the page
    imgs = {to_blind[i]: "data:image/jpeg;base64," + base64.b64encode((D / "img" / f"{i}.jpg").read_bytes()).decode()
            for i in ids}
    html = html.replace(m.group(0), "IDS=" + json.dumps(blind), 1)
    n = html.count("'img/'+")
    html = re.sub(r"'img/'\+(\w+(?:\[[^\]]+\])?)\+'\.jpg'", r"IMG[\1]", html)
    assert "'img/'" not in html and n == 2, "image path pattern changed"
    html = html.replace("<script>", "<script>const IMG=" + json.dumps(imgs) + ";\n", 1)
    out = D / "vet_round2.html"
    out.write_text(html, encoding="utf-8")
    print(f"{out}  {out.stat().st_size / 1e6:.1f} MB, {len(blind)} photos")


def unmap(answers):
    M = pd.read_csv(D / "blind_map.csv")
    A = pd.read_csv(answers)
    back = dict(zip(M.blind_id, M.id))
    assert A["id"].isin(back).all(), "unknown ids in the answers"
    A["id"] = A["id"].map(back)
    out = Path(answers).with_name(Path(answers).stem + "_ids.csv")
    A.to_csv(out, index=False)
    print(f"{out}  {len(A)} answers")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "unmap":
        unmap(sys.argv[sys.argv.index("--answers") + 1])
    else:
        build()
