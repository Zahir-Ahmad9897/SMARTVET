"""Figures of the computer-vision paper, drawn from the notebook 08 tables (no training, no photos).

  python tools/paper_figures.py [--tables results/nb08_cv_paper_v1/tables] [--out docs/paper/figures]

Rules followed (Veterinary Sciences, MDPI): PNG, 600 dpi, RGB, full text width 170 mm, text 8 pt, panels lettered.
Colours are the non-blue members of the Okabe-Ito colour-blind-safe set (vermillion, bluish green) plus grey;
the external bars are also hatched, models have their own marker shape, and every key value is printed on the figure.
"""
import argparse, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

VERM, GREEN, GREY, INK, GRID = "#D55E00", "#009E73", "#7A7A7A", "#1A1A1A", "#E3E3E3"
MODELS = ["efficientnet_b0", "resnet50", "convnext_tiny", "mobilenetv4_m", "deit_small"]
NICE = {"efficientnet_b0": "EfficientNet-B0", "resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-T",
        "mobilenetv4_m": "MobileNetV4-M", "deit_small": "DeiT-S"}
MARK = {"efficientnet_b0": "o", "resnet50": "s", "convnext_tiny": "^", "mobilenetv4_m": "D", "deit_small": "v"}
MM = 1 / 25.4


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8,
                         "axes.titlesize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": INK,
                         "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "xtick.color": INK, "ytick.color": INK,
                         "text.color": INK, "axes.labelcolor": INK, "savefig.dpi": 600, "figure.dpi": 150, "legend.frameon": False,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "hatch.linewidth": 0.5})


def save(fig, out, name):
    os.makedirs(out, exist_ok=True); p = os.path.join(out, name + ".png")
    fig.savefig(p, dpi=600, bbox_inches="tight", facecolor="white"); plt.close(fig); return p


def ext_label(tab):
    """Legend text of the external bars, from the table itself: one class only (v1) or several classes (v2)."""
    L = pd.read_csv(f"{tab}/main_ladder.csv"); r = L[L["test"].str.startswith("external, all")].iloc[0]
    if r["n_FMD"] == r["n"]: return "External collection (FMD photos only)"
    return "Photos of other collections with no copy link to ours"


def fig_ladder(tab, out):
    """Grouped bars: accuracy per model under the three tests, value on each bar, inflation marked."""
    I = pd.read_csv(f"{tab}/inflation.csv").set_index("model"); L = pd.read_csv(f"{tab}/main_ladder.csv")
    E = L[L["test"].str.startswith("external, all")].set_index("model")
    fig, ax = plt.subplots(figsize=(170 * MM, 82 * MM)); x = np.arange(len(MODELS)); w = 0.26
    series = [("Random 5-fold (copies can cross folds)", VERM, "", lambda m: (I.loc[m, "acc_random5"], I.loc[m, "acc_random5"] - I.loc[m, "acc_random5_lo"], I.loc[m, "acc_random5_hi"] - I.loc[m, "acc_random5"])),
              ("Grouped 5-fold (each photo stays with its copies)", GREEN, "", lambda m: (I.loc[m, "acc_group5"], I.loc[m, "acc_group5"] - I.loc[m, "acc_group5_lo"], I.loc[m, "acc_group5_hi"] - I.loc[m, "acc_group5"])),
              (ext_label(tab), GREY, "///", lambda m: (E.loc[m, "acc"], E.loc[m, "acc_sd"], E.loc[m, "acc_sd"]))]
    for s, (lab, col, hatch, f) in enumerate(series):
        v = np.array([f(m) for m in MODELS]) * 100; xs = x + (s - 1) * w
        ax.bar(xs, v[:, 0], w * 0.92, color=col, edgecolor="white", linewidth=0.6, hatch=hatch, label=lab, zorder=2)
        ax.errorbar(xs, v[:, 0], yerr=[v[:, 1], v[:, 2]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.8, zorder=3)
        for a, b, hi in zip(xs, v[:, 0], v[:, 2]): ax.text(a, b + hi + 1.0, f"{b:.1f}", ha="center", va="bottom")
    for k, m in enumerate(MODELS):
        ax.text(x[k] - w / 2, 20, f"+{100 * I.loc[m, 'inflation']:.1f}\npoints", ha="center", va="center", color="white", fontweight="bold", zorder=4,
                bbox=dict(boxstyle="round,pad=0.25", facecolor=INK, edgecolor="none"))
    ax.set_xticks(x); ax.set_xticklabels([NICE[m] for m in MODELS]); ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("Accuracy (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, handlelength=1.6)
    ax.text(0.0, -0.13, "Dark label: accuracy added by copies (random minus grouped).", transform=ax.transAxes, va="top")
    return save(fig, out, "fig1_protocols")


def fig_gain(tab, out):
    """Bars = mean gain over the five models per kind of photo; points = single models with 95% interval."""
    S = pd.read_csv(f"{tab}/leaked_subsets.csv")
    subs = [("not leaked", "No copy in\nanother fold"), ("leaked, exact", "Exact copy"), ("leaked, near", "Near copy\n(image hash)"), ("leaked, similar", "Similar copy\n(embedding search)")]
    fig, ax = plt.subplots(figsize=(170 * MM, 80 * MM)); off = np.linspace(-0.26, 0.26, len(MODELS))
    for a, (s, lab) in enumerate(subs):
        G = S[S["subset"] == s].set_index("model").loc[MODELS]; mean = 100 * G["gain"].mean(); col = GREEN if a == 0 else VERM
        ax.bar(a, mean, 0.72, color=col, alpha=0.30, edgecolor=col, linewidth=0.8, zorder=1)
        for k, m in enumerate(MODELS):
            r = G.loc[m]
            ax.errorbar(a + off[k], 100 * r["gain"], yerr=[[100 * (r["gain"] - r["gain_lo"])], [100 * (r["gain_hi"] - r["gain"])]], fmt=MARK[m], color=INK, mfc="white",
                        mew=0.9, ms=4.5, capsize=1.6, elinewidth=0.7, label=NICE[m] if a == 0 else None, zorder=3)
        ax.text(a, 100 * G["gain_hi"].max() + 0.8, f"mean {mean + 0.0:+.1f}".replace("-0.0", "0.0").replace("+0.0", "0.0"), ha="center", va="bottom", fontweight="bold")
    ax.axhline(0, color=INK, lw=0.7); ax.set_xticks(range(len(subs)))
    ax.set_xticklabels([l + chr(10) + "n = " + format(int(S[S["subset"] == s]["n"].iloc[0]), ",") + " photos" for s, l in subs]); ax.set_ylim(-3, 23)
    ax.set_ylabel("Accuracy gain: random minus grouped folds\n(percentage points)"); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), title="Single models (95% interval)", alignment="left", handletextpad=0.3)
    return save(fig, out, "fig2_gain_by_copy_type")


def fig_dose(tab, out):
    """(a) accuracy against the share of test photos copied into training; (b) gain by copy type at the 50% rate."""
    D = pd.read_csv(f"{tab}/dose_response.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(170 * MM, 78 * MM), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.32})
    M = D[D["copy_type"] == "mix"]; lo, hi = [], []
    for m in MODELS:
        G = M[M["model"] == m].sort_values("rate"); x = [0] + list(100 * G["rate"]); y = [100 * G["clean_acc"].iloc[0]] + list(100 * G["acc"])
        ax.plot(x, y, color=VERM, lw=1.1, marker=MARK[m], ms=4.5, mfc="white", mec=INK, mew=0.8, label=NICE[m]); lo.append(y[0]); hi.append(y[-1])
    ax.text(3, 82.2, f"No copies: {min(lo):.1f}–{max(lo):.1f}%", ha="left", va="center")
    ax.text(97, 101.2, f"Every test photo copied: {min(hi):.1f}–{max(hi):.1f}%", ha="right", va="bottom")
    ax.set_xticks([0, 10, 25, 50, 100]); ax.set_xlabel("Test photos with a planted copy in training (%)"); ax.set_ylabel("Accuracy on the same 471 test photos (%)")
    ax.set_ylim(81, 103); ax.set_yticks([85, 90, 95, 100]); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.04), handletextpad=0.3, borderaxespad=0.2); ax.set_title("(a)", loc="left", fontweight="bold")
    types = [("exact", "Exact"), ("flip", "Mirrored"), ("rotate", "Rotated"), ("crop", "Cropped,\nre-saved")]; off = np.linspace(-0.26, 0.26, len(MODELS))
    for a, (t, lab) in enumerate(types):
        G = D[(D["copy_type"] == t) & (D["rate"] == 0.5)].set_index("model").loc[MODELS]; mean = 100 * G["inflation"].mean()
        bx.bar(a, mean, 0.72, color=VERM, alpha=0.30, edgecolor=VERM, linewidth=0.8, zorder=1)
        for k, m in enumerate(MODELS): bx.plot(a + off[k], 100 * G.loc[m, "inflation"], MARK[m], color=INK, mfc="white", mew=0.9, ms=4.5, zorder=3)
        bx.text(a, 100 * G["inflation"].max() + 0.4, f"{mean:.1f}", ha="center", va="bottom", fontweight="bold")
    bx.set_xticks(range(len(types))); bx.set_xticklabels([l for _, l in types]); bx.set_ylim(0, 11); bx.set_ylabel("Accuracy gain at 50% copied (points)")
    bx.yaxis.grid(True, color=GRID, lw=0.5); bx.set_axisbelow(True); bx.set_title("(b)", loc="left", fontweight="bold"); bx.set_xlabel("Kind of planted copy")
    return save(fig, out, "fig3_planted_copies")


def fig_shortcuts(tab, out):
    """Horizontal bars: baselines that cannot see a lesion, internal (grouped folds) and external."""
    B = pd.read_csv(f"{tab}/shortcut_baselines.csv"); B = B[B["proto"] == "group5"].set_index("baseline")
    rows = [("thumb8", "8 × 8 pixel thumbnail"), ("thumb4", "4 × 4 pixel thumbnail"), ("colour_hist", "Colour histogram"), ("body_part_shown", "Body part shown"), ("permuted_labels_thumb8", "Shuffled labels (control)")]
    fig, ax = plt.subplots(figsize=(170 * MM, 70 * MM)); y = np.arange(len(rows))[::-1]; h = 0.36
    for k, (b, lab) in enumerate(rows):
        r = B.loc[b]; v = 100 * r["acc_internal"]
        ax.barh(y[k] + h / 2, v, h, color=GREEN, edgecolor="white", linewidth=0.6, label="Development photos, grouped 5-fold" if k == 0 else None, zorder=2)
        ax.errorbar(v, y[k] + h / 2, xerr=[[v - 100 * r["acc_lo"]], [100 * r["acc_hi"] - v]], fmt="none", ecolor=INK, elinewidth=0.7, capsize=1.8, zorder=3)
        ax.text(100 * r["acc_hi"] + 1, y[k] + h / 2, f"{v:.1f}", va="center")
        if pd.notna(r["acc_external"]):
            e = 100 * r["acc_external"]
            ax.barh(y[k] - h / 2, e, h, color=GREY, edgecolor="white", linewidth=0.6, hatch="///", label=ext_label(tab) if k == 0 else None, zorder=2)
            ax.text(e + 1, y[k] - h / 2, f"{e:.1f}", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=0.5), zorder=5)
        else:
            ax.text(1, y[k] - h / 2, "not available (tag not assigned to external photos)", va="center", color=GREY, style="italic")
    ax.axvline(100 / 3, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=4); ax.text(100 / 3 + 1, len(rows) - 0.42, "chance (33.3%)", ha="left", va="bottom")
    ax.set_yticks(y); ax.set_yticklabels([l for _, l in rows]); ax.set_xlim(0, 100); ax.set_ylim(-0.6, len(rows) - 0.1); ax.set_xlabel("Accuracy (%)")
    ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.legend(loc="lower right")
    return save(fig, out, "fig4_shortcut_baselines")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tables", default="results/nb08_cv_paper_v1/tables"); ap.add_argument("--out", default="docs/paper/figures")
    a = ap.parse_args(); style()
    for f in (fig_ladder, fig_gain, fig_dose, fig_shortcuts): print(f(a.tables, a.out))
