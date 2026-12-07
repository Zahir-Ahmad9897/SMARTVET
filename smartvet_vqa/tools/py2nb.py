"""Make the .ipynb twin of a notebooks/v2 .py file (same cells).

    python tools/py2nb.py notebooks/v2/08_cv_leakage_paper.py

Cells start at '# %% [markdown]' (text, lines begin with '# ') or '# %% <title>' (code; the title becomes the first comment line).
"""
import json, sys
from pathlib import Path

def convert(py: Path) -> Path:
    cells, kind, buf = [], None, []
    def flush():
        if kind is None: return
        lines = buf[:]
        while lines and not lines[-1].strip(): lines.pop()
        src = [l + "\n" for l in lines[:-1]] + lines[-1:] if lines else []
        cell = {"cell_type": kind, "metadata": {}, "source": src}
        if kind == "code": cell.update({"execution_count": None, "outputs": []})
        cells.append(cell)
    for line in py.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            flush(); title = line[4:].strip(); buf = []
            if title == "[markdown]": kind = "markdown"
            else:
                kind = "code"
                if title: buf.append("# " + title)
        elif kind == "markdown":
            buf.append(line[2:] if line.startswith("# ") else line.lstrip("#"))
        elif kind == "code":
            buf.append(line)
    flush()
    nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                       "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
          "nbformat": 4, "nbformat_minor": 5}
    out = py.with_suffix(".ipynb")
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out

if __name__ == "__main__":
    for a in sys.argv[1:]:
        o = convert(Path(a)); n = json.loads(o.read_text(encoding="utf-8"))["cells"]
        print(o, "| cells:", len(n), "| code:", sum(c["cell_type"] == "code" for c in n))
