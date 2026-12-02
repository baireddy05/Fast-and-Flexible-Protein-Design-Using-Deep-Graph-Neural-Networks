"""Generate 300-DPI IEEE-ready figures from verified cohort and serving benchmark JSONs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "paper/figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})


def plot_fig2_cath_length(cohort: dict):
    val_cath = cohort["validation"]["by_cath_class"]
    test_cath = cohort["test"]["by_cath_class"]
    classes = [c for c in ("Mainly Alpha", "Mainly Beta", "Alpha Beta", "Few Secondary Structures") if c in val_cath]
    short_labels = {
        "Mainly Alpha": "Mainly α",
        "Mainly Beta": "Mainly β",
        "Alpha Beta": "α/β",
        "Few Secondary Structures": "Few SS",
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300)

    x = np.arange(len(classes))
    w = 0.25
    series = [
        ("Published Net (Val, n=1,283)", [val_cath[c]["metrics"]["reference"] for c in classes], "#1b4f72"),
        ("Published Net (Test, n=1,420)", [test_cath[c]["metrics"]["reference"] for c in classes], "#2e86c1"),
        ("Always-L Baseline (Val)", [val_cath[c]["metrics"]["always_l"] for c in classes], "#7f8c8d"),
    ]
    for idx, (label, items, color) in enumerate(series):
        vals = np.array([m["mean_per_sequence"] * 100 for m in items])
        lo = np.array([(m["mean_per_sequence"] - m["ci95_low"]) * 100 for m in items])
        hi = np.array([(m["ci95_high"] - m["mean_per_sequence"]) * 100 for m in items])
        bars = ax1.bar(x + (idx - 1) * w, vals, w, label=label, color=color, yerr=[lo, hi],
                       capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#222"})
        for b, v, h in zip(bars, vals, hi):
            ax1.text(b.get_x() + b.get_width() / 2, v + h + 0.55, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{short_labels[c]}\n({val_cath[c]['n_proteins']}/{test_cath[c]['n_proteins']})" for c in classes])
    ax1.set_ylabel("Mean Sequence Recovery (%)")
    ax1.set_title("(a) Recovery by CATH Structural Class")
    ax1.set_ylim(0, 46)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)

    val_len = cohort["validation"]["by_length_bin"]
    test_len = cohort["test"]["by_length_bin"]
    bins = [b for b in ("<80", "80-149", "150-249", ">=250") if b in val_len]
    x2 = np.arange(len(bins))
    w2 = 0.25
    len_series = [
        ("Published Net (Val)", [val_len[b]["metrics"]["reference"] for b in bins], "#1b4f72"),
        ("Published Net (Test)", [test_len[b]["metrics"]["reference"] for b in bins], "#2e86c1"),
        ("Always-L Baseline (Val)", [val_len[b]["metrics"]["always_l"] for b in bins], "#7f8c8d"),
    ]
    for idx, (label, items, color) in enumerate(len_series):
        vals = np.array([m["mean_per_sequence"] * 100 for m in items])
        lo = np.array([(m["mean_per_sequence"] - m["ci95_low"]) * 100 for m in items])
        hi = np.array([(m["ci95_high"] - m["mean_per_sequence"]) * 100 for m in items])
        bars = ax2.bar(x2 + (idx - 1) * w2, vals, w2, label=label, color=color, yerr=[lo, hi],
                       capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#222"})
        for b, v, h in zip(bars, vals, hi):
            ax2.text(b.get_x() + b.get_width() / 2, v + h + 0.55, f"{v:.1f}", ha="center", va="bottom", fontsize=6.6)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([f"{b} res\n({val_len[b]['n_proteins']}/{test_len[b]['n_proteins']})" for b in bins])
    ax2.set_ylabel("Mean Sequence Recovery (%)")
    ax2.set_title("(b) Recovery by Sequence Length Bin")
    ax2.set_ylim(0, 46)
    ax2.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle("Published ProteinSolver Recovery Across CATH Classes and Chain Lengths (95% Family-Bootstrap CI)",
                 fontsize=10.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_cath_length_recovery.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig3_aa_distribution(cohort: dict):
    val_hist = cohort["validation_histograms"]
    test_hist = cohort["test_histograms"]
    aas = list("ACDEFGHIKLMNPQRSTVWY")
    val_tot = sum(val_hist["native"].values())
    test_tot = sum(test_hist["native"].values())
    nat = np.array([val_hist["native"][a] / val_tot * 100 for a in aas])
    ref_val = np.array([val_hist["reference"][a] / val_tot * 100 for a in aas])
    ref_test = np.array([test_hist["reference"][a] / test_tot * 100 for a in aas])

    x = np.arange(len(aas))
    w = 0.27
    fig, ax = plt.subplots(figsize=(10.2, 3.6), dpi=300)
    ax.bar(x - w, nat, w, label=f"Native Distribution (Val, {val_tot:,} sites)", color="#5d6d7e")
    ax.bar(x, ref_val, w, label="Published Net Top-1 (Val, 20/20 AAs active)", color="#1b4f72")
    ax.bar(x + w, ref_test, w, label=f"Published Net Top-1 (Test, {test_tot:,} sites)", color="#16a085")

    ax.set_xticks(x)
    ax.set_xticklabels(aas, fontweight="bold")
    ax.set_ylabel("Share of Residues (%)")
    ax.set_xlabel("Standard Amino Acid")
    ax.set_title("Published ProteinSolver Amino-Acid Prediction Profile vs. Native Frequency (All Positions Masked)")
    ax.set_ylim(0, max(nat.max(), ref_val.max(), ref_test.max()) + 3.2)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_aa_distribution.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig4_latency_and_muts(serv: dict):
    folds = serv["folds"]
    muts = serv["mutation_mode_comparison"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300)

    lengths = [f["length"] for f in folds]
    os_ms = [f["oneshot_latency_ms_median"] for f in folds]
    inc_folds = [f for f in folds if "incremental" in f]
    inc_len = [f["length"] for f in inc_folds]
    inc_ms = [f["incremental"]["latency_ms"] for f in inc_folds]

    ax1.plot(lengths, os_ms, "o-", color="#1b4f72", lw=2, markersize=6, label="One-Shot O(1) (TorchScript CPU)")
    ax1.plot(inc_len, inc_ms, "s--", color="#d35400", lw=2, markersize=6, label="Incremental O(N) (TorchScript CPU)")
    os_offsets = {"1VII": (6, -9), "1CRN": (7, -6), "1UBQ": (7, -7), "4Z8J": (8, -6), "4UNU": (-12, 10), "1OC7": (0, 8), "1N5U": (-6, 8)}
    for f in folds:
        ax1.annotate(f"{f['pdb']} ({f['oneshot_latency_ms_median']:.0f}ms)" if f["length"] > 100 else f["pdb"],
                     (f["length"], f["oneshot_latency_ms_median"]),
                     textcoords="offset points", xytext=os_offsets[f["pdb"]], ha="left" if f["length"] < 200 else "center", fontsize=6.8)
    inc_offsets = {"1VII": (7, -3), "1CRN": (8, 0), "1UBQ": (8, -2), "4Z8J": (-8, 8), "4UNU": (9, -3)}
    for f in inc_folds:
        val = f["incremental"]["latency_ms"]
        txt = f"{val/1000:.2f}s" if val >= 1000 else f"{val:.0f}ms"
        ax1.annotate(f"{f['pdb']} {txt}", (f["length"], val),
                     textcoords="offset points", xytext=inc_offsets[f["pdb"]],
                     ha="right" if f["pdb"] == "4Z8J" else "left", fontsize=6.8, color="#a04000")
    ax1.set_yscale("log")
    ax1.set_xlim(0, 620)
    ax1.set_ylim(3, 10000)
    ax1.set_xlabel("Chain Length (residues)")
    ax1.set_ylabel("CPU Inference Time (ms, log scale)")
    ax1.set_title("(a) CPU Decoding Latency Across 7 Protein Folds")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.95)

    colors = {"1VII": "#16a085", "1CRN": "#2e86c1", "1UBQ": "#7d3c98"}
    for code, data in muts.items():
        ax2.scatter(data["full_scores"], data["site_scores"], s=24, alpha=0.82, color=colors[code],
                    label=f"{code} (N={data['length']}): r={data['pearson_r']:.3f}, ρ={data['spearman_rho']:.3f}, {data['speedup']:.1f}× faster")
    ax2.axvline(0, color="#666", lw=0.8, ls=":")
    ax2.axhline(0, color="#666", lw=0.8, ls=":")
    ax2.set_xlabel("Full-Sequence Score Change ΔScore_full (N passes)")
    ax2.set_ylabel("Single-Site Logit Change ΔScore_site (1 pass)")
    ax2.set_title(f"(b) Single-Pass Site vs. Full Mutation Scoring ({next(iter(muts.values()))['n_mutations']} muts/protein)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle("Structure Studio CPU Efficiency: TorchScript Scaling & Fast Site Mutation Approximation",
                 fontsize=10.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_latency_and_mutation_speedup.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig5_multifold_validation(serv: dict):
    dmp = serv["multifold_dmpfold2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300)

    proteins = ["1VII", "1CRN", "1UBQ"]
    categories = [
        ("Native Control", {"1VII": "native", "1CRN": "native", "1UBQ": "native"}, "#2c3e50"),
        ("Partial-6 Redesign", {"1VII": "partial_6", "1CRN": "partial_6", "1UBQ": "rank-1"}, "#16a085"),
        ("Whole-Chain Incremental", {"1VII": "incremental", "1CRN": "incremental", "1UBQ": "incremental"}, "#2e86c1"),
        ("Whole-Chain One-Shot", {"1VII": "oneshot", "1CRN": "oneshot", "1UBQ": "oneshot"}, "#e67e22"),
    ]
    x = np.arange(len(proteins))
    w = 0.19
    for idx, (label, key_map, color) in enumerate(categories):
        rmsds = []
        confs = []
        for p in proteins:
            row = next(r for r in dmp[p]["results"] if r["label"] == key_map[p])
            rmsds.append(row["ca_rmsd_angstrom"])
            confs.append(row["mean_folding_confidence"])
        bars1 = ax1.bar(x + (idx - 1.5) * w, rmsds, w, label=label, color=color)
        for b, v in zip(bars1, rmsds):
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=6.7)
        bars2 = ax2.bar(x + (idx - 1.5) * w, confs, w, label=label, color=color)
        for b, v in zip(bars2, confs):
            ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.7)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{p}\n({dmp[p]['length']} res)" for p in proteins])
    ax1.set_ylabel(r"Template-Free DMPfold2 $\mathrm{C}_\alpha$ RMSD ($\mathrm{\AA}$, lower=better)")
    ax1.set_title("(a) Multi-Fold 3D Structural Validation (DMPfold2)")
    ax1.set_ylim(0, max(r["ca_rmsd_angstrom"] for p in proteins for r in dmp[p]["results"]) + 1.6)
    ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95)

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{p}\n({dmp[p]['length']} res)" for p in proteins])
    ax2.set_ylabel("DMPfold2 Mean Folding Confidence (0–1, higher=better)")
    ax2.set_title("(b) Multi-Fold Predicted Structure Confidence")
    ax2.set_ylim(0, 1.0)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle("Template-Free Multi-Fold DMPfold2 Structural Agreement and Confidence Across Decoding Strategies",
                 fontsize=10.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig5_multifold_dmpfold2.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cohort = json.loads((ROOT / "data/validation/ieee-cohort-breakdown.json").read_text(encoding="utf-8"))
    serv = json.loads((ROOT / "data/validation/ieee-serving-benchmarks.json").read_text(encoding="utf-8"))
    plot_fig2_cath_length(cohort)
    plot_fig3_aa_distribution(cohort)
    plot_fig4_latency_and_muts(serv)
    plot_fig5_multifold_validation(serv)
    print("Generated 4 IEEE figures in:", OUT_DIR)


if __name__ == "__main__":
    main()
