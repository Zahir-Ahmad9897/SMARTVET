"""Print every number that the CV paper text uses, from the notebook 08 tables (no training).

  python tools/paper_numbers.py [--tables results/nb08_cv_paper_v2/tables]

Use it to check the manuscript: each line names the place in the paper and gives the value or the range over the five models.
"""
import argparse, json, os
import pandas as pd

M = ["efficientnet_b0", "resnet50", "convnext_tiny", "mobilenetv4_m", "deit_small"]
def rng(s, k=100, d=1): return f"{k * s.min():.{d}f} to {k * s.max():.{d}f}"
def per(s, k=100, d=1): return ", ".join(f"{k * s[m]:.{d}f}" for m in M)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tables", default="results/nb08_cv_paper_v2/tables"); a = ap.parse_args()
    T = a.tables; R = lambda n: pd.read_csv(os.path.join(T, n + ".csv"))
    S = R("audit_sources").set_index("source"); print("SOURCES\n", S[["images", "n_FMD", "n_Healthy", "n_LSD", "copy_groups", "images_in_copy_groups", "share_in_copy_groups", "largest_group", "pairs_exact", "pairs_near", "pairs_similar", "groups_with_two_labels", "images_linked_to_another_source"]].to_string())
    print("CROSS\n", R("audit_cross_source_pairs").to_string(index=False))
    print("LEAK RATES\n", R("leak_rates").round(3).to_string(index=False))
    th = os.path.join(os.path.dirname(T.rstrip("/\\")), "threshold_sensitivity.csv")
    if os.path.exists(th): print("THRESHOLDS\n", pd.read_csv(th).iloc[:, :8].round(3).to_string(index=False))
    I = R("inflation").set_index("model")
    print("\nTABLE 2 (model order:", ", ".join(M), ")")
    for m in M:
        r = I.loc[m]; print(f"  {m}: random {100*r.acc_random5:.1f} [{100*r.acc_random5_lo:.1f}, {100*r.acc_random5_hi:.1f}]  grouped {100*r.acc_group5:.1f} [{100*r.acc_group5_lo:.1f}, {100*r.acc_group5_hi:.1f}]  inflation {100*r.inflation:.1f} [{100*r.inflation_lo:.1f}, {100*r.inflation_hi:.1f}]  holm p max {r.mcnemar_p_holm_max:.1e}  seeds sig {int(r['seeds_significant_holm_0.05'])}/{int(r.seeds)}")
    print("  random range", rng(I.acc_random5), "| grouped", rng(I.acc_group5), "| inflation", rng(I.inflation))
    L = R("main_ladder")
    for t in L.test.unique():
        d = L[L.test == t].set_index("model").loc[M]
        print(f"LADDER {t}: n={int(d.n.iloc[0])} FMD/LSD/Healthy={int(d.n_FMD.iloc[0])}/{int(d.n_LSD.iloc[0])}/{int(d.n_Healthy.iloc[0])} acc {per(d.acc)} | range {rng(d.acc)} | bal {rng(d.balanced_acc)} | miss {per(d.miss_rate)} ({rng(d.miss_rate)}) | recall FMD {rng(d.recall_FMD)} LSD {rng(d.recall_LSD)} Healthy {rng(d.recall_Healthy)} | macroAUROC {rng(d.auroc_macro, 1, 3)} | ECE {rng(d.ece, 1, 3)}")
    G = R("group_counted_once")
    for p in G.proto.unique():
        d = G[G.proto == p].set_index("model").loc[M]; print(f"GROUP ONCE {p}: groups {int(d.groups.iloc[0])} acc {per(d.acc_group_counted_once)} | gap {per(d.gap_random_minus_grouped)} [{rng(d.gap_lo)} ; {rng(d.gap_hi)}]")
    Ls = R("leaked_subsets")
    for s in Ls.subset.unique():
        d = Ls[Ls.subset == s].set_index("model").loc[M]; print(f"SUBSET {s}: n={int(d.n.iloc[0])} random {rng(d.acc_random5)} grouped {rng(d.acc_group5)} gain {rng(d.gain)} lo {rng(d.gain_lo)} hi {rng(d.gain_hi)}")
    V = R("released_vs_clean_split"); c = "proto" if "proto" in V.columns else V.columns[0]
    for p in V[c].unique():
        d = V[V[c] == p].set_index("model").loc[M]; print(f"SPLIT {p}: n={int(d.n.iloc[0])} acc {rng(d.acc)} miss {rng(d.miss_rate)}")
    D = R("dose_response")
    d0 = D[(D.copy_type == "mix")].groupby("model").first().loc[M]; print(f"PLANTED: test photos {int(d0.n.iloc[0])}; no copies acc {per(d0.clean_acc)} ({rng(d0.clean_acc)})")
    for (ct, rt), d in D.groupby(["copy_type", "rate"], sort=False):
        d = d.set_index("model").loc[M]; print(f"  {ct} rate {rt}: with copy n={int(d.n_with_copy.iloc[0])} acc {rng(d.acc)} | gain {rng(d.inflation)} | acc on photos with copy {rng(d.acc_with_copy)} | seeds {int(d.seeds.iloc[0])}")
    for n in ("planted_copies_control", "second_fold_assignment", "copy_rule_sensitivity"):
        if os.path.exists(os.path.join(T, n + ".csv")): print(n.upper() + "\n", R(n).round(3).to_string(index=False))
    B = R("shortcut_baselines"); print("BASELINES\n", B.round(3).to_string(index=False))
    print("BODY PART x CLASS\n", R("class_by_body_part").to_string(index=False))
    U = R("accuracy_usual_vs_unusual_class")
    for p in U.proto.unique():
        d = U[U.proto == p].set_index("model").loc[M]; print(f"USUAL {p}: unusual n={int(d.n_unusual.iloc[0])} {rng(d.acc_unusual_class)} | usual n={int(d.n_usual.iloc[0])} {rng(d.acc_usual_class)}")
    C = R("image_controls")
    for p in C.proto.unique():
        d = C[C.proto == p].set_index("model").loc[M]; print(f"CONTROLS {p}: " + " | ".join(f"{k} {per(d[k])}" for k in d.columns if k not in ("proto",)))
    W = R("vet_confirmed_subset")
    for p in W.proto.unique():
        d = W[W.proto == p].set_index("model").loc[M]; print(f"VET {p}: n={int(d.n.iloc[0])} vs vet {rng(d.acc_vs_vet_diagnosis)} vs dataset {rng(d.acc_vs_dataset_label)} changed {100*d.labels_changed_by_vet.iloc[0]:.1f}%")
    E = R("efficiency").set_index("model").loc[M]; print("EFFICIENCY\n", E[["params_M", "gflops", "cpu_ms_1thread", "weights_mb_fp32"]].round(2).to_string())
    P = R("public_sets_inflation")
    for s in P.data.unique():
        d = P[P.data == s].set_index("model").loc[M]; print(f"PUBLIC {s}: n={int(d.n.iloc[0])} random {rng(d.acc_random5)} grouped {rng(d.acc_group5)} inflation {per(d.inflation)} lo {per(d.inflation_lo)} hi {per(d.inflation_hi)} seeds {int(d.seeds.iloc[0])}")
    Q = R("published_recipe")
    for s in Q.data.unique():
        d = Q[Q.data == s]; r = d[d.proto == "random"].set_index("encoder"); g = d[d.proto == "grouped"].set_index("encoder")
        print(f"RECIPE {s}: random {rng(r.acc)} grouped {rng(g.acc)} gap {rng(r.acc_random_minus_grouped)} | " + ", ".join(f"{e} {100*r.acc[e]:.1f}/{100*g.acc[e]:.1f}" for e in r.index))
    print("BOUND (share leaked x grouped error on leaked photos):", ", ".join(f"{100 * 1091 / 2317 * (1 - Ls[(Ls.model == m) & (Ls.subset == 'leaked, any type')].acc_group5.iloc[0]):.1f}" for m in M) if (Ls.subset == "leaked, any type").any() else "")

if __name__ == "__main__":
    main()
