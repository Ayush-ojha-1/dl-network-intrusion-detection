"""Publication-quality comparison plots for Stage-1 vs. Stage-2 zero-day NIDS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

sns.set_theme(style="whitegrid", context="notebook")

STAGE1_COLOR = "#3B6B9B"
STAGE2_COLOR = "#D96B27"
BENIGN_COLOR = "#2A9D8F"
ATTACK_COLOR = "#E76F51"


def _load_results(results_dir: Path, dataset: str, seed: int) -> tuple[dict, dict]:
    s1 = json.loads((results_dir / f"{dataset}_stage1_seed{seed}.json").read_text(encoding="utf-8"))
    s2 = json.loads((results_dir / f"{dataset}_stage2_seed{seed}.json").read_text(encoding="utf-8"))
    return s1, s2


def _collect_summary_df(s1: dict, s2: dict) -> pd.DataFrame:
    rows = []
    for stage_label, res in [("Stage 1", s1), ("Stage 2", s2)]:
        for name, info in res["models"].items():
            m = info["metrics"]
            lat = info.get("inference_ms_per_1k_flows")
            if lat is None:
                lat = info.get("meta", {}).get("latency_ms_per_1k_flows", np.nan)
            rows.append(
                {
                    "Stage": stage_label,
                    "Model": name,
                    "Label": f"{name} (S1)" if stage_label == "Stage 1" else f"{name} (S2)",
                    "ROC-AUC": m["roc_auc"],
                    "PR-AUC": m["pr_auc"],
                    "Recall@1%FPR": m["recall_at_1pct_fpr"],
                    "Recall@5%FPR": m["recall_at_5pct_fpr"],
                    "Macro-F1(p95)": m["thresholds"]["p95"]["macro_f1"],
                    "ECE": m["ece"],
                    "Latency(ms/1k)": lat,
                }
            )
    return pd.DataFrame(rows)


def plot_metric_comparison(df: pd.DataFrame, dataset: str, out_dir: Path) -> Path:
    metrics = ["ROC-AUC", "Recall@1%FPR", "Recall@5%FPR", "Macro-F1(p95)"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    df_plot = df.sort_values(["Stage", "ROC-AUC"], ascending=[True, True]).reset_index(drop=True)
    colors = [STAGE1_COLOR if st == "Stage 1" else STAGE2_COLOR for st in df_plot["Stage"]]

    for ax, col in zip(axes.flat, metrics):
        bars = ax.barh(df_plot["Label"], df_plot[col], color=colors, edgecolor="white", height=0.72)
        ax.set_title(col, fontsize=12, fontweight="bold")
        lo = max(0.0, float(df_plot[col].min()) - 0.08)
        if col == "ROC-AUC":
            lo = max(0.85, lo)
        ax.set_xlim(lo, min(1.03, float(df_plot[col].max()) + 0.04))
        for bar, val in zip(bars, df_plot[col]):
            ax.text(
                val + 0.002,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}",
                va="center",
                fontsize=8,
            )

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=STAGE1_COLOR, label="Stage 1 (Base Models)"),
        Patch(facecolor=STAGE2_COLOR, label="Stage 2 (Leak-Free Stackers)"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", ncol=2, frameon=False, fontsize=11, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle(f"{dataset.upper()} — Stage 1 vs. Stage 2 Metric Comparison", fontsize=14, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.935])
    path = out_dir / "01_stage1_vs_stage2_metrics.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_roc_and_pr_curves(
    dataset: str,
    data_dir: Path,
    art_root: Path,
    out_dir: Path,
    seed: int,
) -> Path:
    y_bin = np.load(data_dir / "y_test_binary.npy")
    candidates = [
        ("stage1", "pca", "#7F8C8D", "--"),
        ("stage1", "iforest", "#2E86AB", "--"),
        ("stage1", "dae", "#1B998B", "--"),
        ("stage1", "res_ae", "#1B365D", "-."),
        ("stage2", "mean_zscore", "#E76F51", "-"),
        ("stage2", "rank_mean", "#D62828", "-"),
        ("stage2", "latent_iforest", "#9B5DE5", ":"),
        ("stage2", "final_stacked_nids", "#000000", "-"),
    ]

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(14, 6))
    for stage, name, color, ls in candidates:
        p = art_root / stage / dataset / f"{name}_test_scores_seed{seed}.npy"
        if not p.exists():
            continue
        scores = np.load(p)
        fpr, tpr, _ = roc_curve(y_bin, scores)
        prec, rec, _ = precision_recall_curve(y_bin, scores)
        # Subsample curve points for fast clean rendering
        idx_r = np.linspace(0, len(fpr) - 1, min(2000, len(fpr))).astype(int)
        idx_p = np.linspace(0, len(rec) - 1, min(2000, len(rec))).astype(int)
        tag = f"{name} ({'S1' if stage == 'stage1' else 'S2'})"
        ax_roc.plot(fpr[idx_r], tpr[idx_r], label=tag, color=color, linestyle=ls, linewidth=2.0)
        ax_pr.plot(rec[idx_p], prec[idx_p], label=tag, color=color, linestyle=ls, linewidth=2.0)

    ax_roc.plot([0, 1], [0, 1], "k:", alpha=0.4)
    ax_roc.set_xlim(-0.005, 0.20)
    ax_roc.set_ylim(0.30, 1.01)
    ax_roc.set_title("ROC Curve (Zoomed: Low FPR 0%–20%)", fontsize=12, fontweight="bold")
    ax_roc.set_xlabel("False Positive Rate (FPR)")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.legend(loc="lower right", fontsize=8.5)

    ax_pr.set_title("Precision-Recall Curve", fontsize=12, fontweight="bold")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_xlim(0.0, 1.01)
    ax_pr.set_ylim(max(0.5, float(y_bin.mean()) - 0.1), 1.01)
    ax_pr.legend(loc="lower left", fontsize=8.5)

    fig.suptitle(f"{dataset.upper()} — ROC & Precision-Recall Curves (Stage 1 vs. Stage 2)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    path = out_dir / "02_roc_and_pr_curves.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_error_histograms(
    dataset: str,
    data_dir: Path,
    art_root: Path,
    out_dir: Path,
    seed: int,
) -> Path:
    y_bin = np.load(data_dir / "y_test_binary.npy")
    pairs = [
        ("stage1", "res_ae", "Best Stage 1: res_ae"),
        ("stage2", "rank_mean", "Stage 2: rank_mean"),
        ("stage2", "final_stacked_nids", "Final: ZeroDayStackedNIDS"),
    ]
    available = [(st, nm, title) for st, nm, title in pairs if (art_root / st / dataset / f"{nm}_test_scores_seed{seed}.npy").exists()]

    fig, axes = plt.subplots(1, len(available), figsize=(5.5 * len(available), 4.6))
    if len(available) == 1:
        axes = [axes]

    for ax, (stage, name, title) in zip(axes, available):
        val_sc = np.load(art_root / stage / dataset / f"{name}_val_scores_seed{seed}.npy")
        test_sc = np.load(art_root / stage / dataset / f"{name}_test_scores_seed{seed}.npy")
        tau = float(np.percentile(val_sc, 95))

        if name == "rank_mean":
            b_vals = test_sc[y_bin == 0]
            a_vals = test_sc[y_bin == 1]
            xlabel = "Mean Benign-Percentile Rank (ECDF)"
        else:
            shift = max(0.0, -float(np.min(test_sc)) + 1e-6)
            b_vals = np.log10(np.maximum(test_sc[y_bin == 0] + shift, 1e-6))
            a_vals = np.log10(np.maximum(test_sc[y_bin == 1] + shift, 1e-6))
            tau = float(np.log10(max(tau + shift, 1e-6)))
            xlabel = "log10(Shifted Anomaly Score)"

        ax.hist(b_vals, bins=60, density=True, alpha=0.55, color=BENIGN_COLOR, label="Benign")
        ax.hist(a_vals, bins=60, density=True, alpha=0.55, color=ATTACK_COLOR, label="Attack")
        ax.axvline(tau, color="#1D3557", linestyle="--", linewidth=2, label="τ (p95 val)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend(fontsize=8.5)

    fig.suptitle(f"{dataset.upper()} — Benign vs. Attack Score Separation", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    path = out_dir / "03_error_distribution_histograms.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_per_attack_heatmap(s1: dict, s2: dict, dataset: str, out_dir: Path) -> Path:
    data: dict[str, dict[str, float]] = {}
    for stage_tag, res in [("S1", s1), ("S2", s2)]:
        for name, info in res["models"].items():
            col = f"{name} ({stage_tag})"
            data[col] = {
                atk: vals["recall_at_p95"] * 100.0
                for atk, vals in info["metrics"]["per_attack_recall_p95"].items()
            }
    hm_df = pd.DataFrame(data)
    hm_df["__avg__"] = hm_df.mean(axis=1)
    hm_df = hm_df.sort_values("__avg__", ascending=True).drop(columns="__avg__")

    fig_h = max(6.0, 0.45 * len(hm_df) + 2.0)
    fig, ax = plt.subplots(figsize=(13.5, fig_h))
    sns.heatmap(
        hm_df,
        annot=True,
        fmt=".1f",
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        linewidths=0.4,
        cbar_kws={"label": "Recall @ p95 Threshold (%)"},
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title(f"{dataset.upper()} — Per-Attack Recall (%) Heatmap: Stage 1 vs. Stage 2", fontsize=13, fontweight="bold")
    ax.set_xlabel("Model (S1 = Stage 1, S2 = Stage 2)")
    ax.set_ylabel("Attack Sub-Type (Hardest at Top)")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    path = out_dir / "04_per_attack_recall_heatmap.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_recall_delta(s1: dict, s2: dict, dataset: str, out_dir: Path) -> Path:
    s1_name = "res_ae" if "res_ae" in s1["models"] else max(s1["models"], key=lambda k: s1["models"][k]["metrics"]["roc_auc"])
    s2_name = "final_stacked_nids" if "final_stacked_nids" in s2["models"] else ("rank_mean" if "rank_mean" in s2["models"] else max(s2["models"], key=lambda k: s2["models"][k]["metrics"]["roc_auc"]))

    rec1 = s1["models"][s1_name]["metrics"]["per_attack_recall_p95"]
    rec2 = s2["models"][s2_name]["metrics"]["per_attack_recall_p95"]
    attacks = sorted(set(rec1) & set(rec2))
    deltas = [(atk, (rec2[atk]["recall_at_p95"] - rec1[atk]["recall_at_p95"]) * 100.0) for atk in attacks]
    deltas.sort(key=lambda x: x[1])

    labels = [x[0] for x in deltas]
    vals = [x[1] for x in deltas]
    colors = ["#2A9D8F" if v >= 0 else "#E76F51" for v in vals]

    fig, ax = plt.subplots(figsize=(10, max(5, 0.38 * len(labels) + 1.5)))
    bars = ax.barh(labels, vals, color=colors, edgecolor="white")
    ax.axvline(0.0, color="black", linewidth=1)
    for bar, v in zip(bars, vals):
        ax.text(v + (0.25 if v >= 0 else -0.25), bar.get_y() + bar.get_height() / 2, f"{v:+.2f}%", va="center", ha="left" if v >= 0 else "right", fontsize=8)

    lo_x = min(min(vals), 0.0) - 2.2
    hi_x = max(max(vals), 0.0) + 2.2
    ax.set_xlim(lo_x, hi_x)
    ax.set_title(f"{dataset.upper()} — Per-Attack Recall Change: {s2_name} (S2) minus {s1_name} (S1)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Recall Difference (Percentage Points)")
    fig.tight_layout()
    path = out_dir / "05_recall_delta_stage2_vs_stage1.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_calibration_and_latency(df: pd.DataFrame, dataset: str, out_dir: Path) -> Path:
    fig, (ax_ece, ax_lat) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    df_ece = df.sort_values("ECE", ascending=True)
    c_ece = [STAGE1_COLOR if s == "Stage 1" else STAGE2_COLOR for s in df_ece["Stage"]]
    ax_ece.barh(df_ece["Label"], df_ece["ECE"], color=c_ece)
    ax_ece.set_title("Expected Calibration Error (Lower = Better)", fontsize=11.5, fontweight="bold")
    ax_ece.set_xlabel("ECE")

    df_lat = df.dropna(subset=["Latency(ms/1k)"])
    for stage, color, marker in [("Stage 1", STAGE1_COLOR, "o"), ("Stage 2", STAGE2_COLOR, "D")]:
        sub = df_lat[df_lat["Stage"] == stage]
        ax_lat.scatter(sub["Latency(ms/1k)"], sub["ROC-AUC"], c=color, marker=marker, s=90, label=stage, edgecolor="white", linewidth=0.8)
        for _, row in sub.iterrows():
            ax_lat.annotate(row["Model"], (row["Latency(ms/1k)"], row["ROC-AUC"]), fontsize=7.5, xytext=(5, 4), textcoords="offset points")

    ax_lat.set_title("ROC-AUC vs. Inference Latency (Top-Left = Best)", fontsize=11.5, fontweight="bold")
    ax_lat.set_xlabel("Inference Latency (ms per 1,000 flows)")
    ax_lat.set_ylabel("ROC-AUC")
    ax_lat.legend()

    fig.suptitle(f"{dataset.upper()} — Calibration & Efficiency Trade-offs", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    path = out_dir / "06_calibration_and_latency.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def generate_all_plots(
    dataset: str,
    processed_root: Path = Path("data/processed"),
    artifacts_root: Path = Path("artifacts"),
    results_dir: Path = Path("results"),
    seed: int = 42,
) -> list[Path]:
    out_dir = results_dir / "figures" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = processed_root / dataset

    s1, s2 = _load_results(results_dir, dataset, seed)
    df = _collect_summary_df(s1, s2)

    paths = [
        plot_metric_comparison(df, dataset, out_dir),
        plot_roc_and_pr_curves(dataset, data_dir, artifacts_root, out_dir, seed),
        plot_error_histograms(dataset, data_dir, artifacts_root, out_dir, seed),
        plot_per_attack_heatmap(s1, s2, dataset, out_dir),
        plot_recall_delta(s1, s2, dataset, out_dir),
        plot_calibration_and_latency(df, dataset, out_dir),
    ]
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage-1 vs. Stage-2 comparison charts.")
    parser.add_argument("--dataset", type=str, default="iomt", choices=["in_domain", "temporal", "iomt"])
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-root", type=Path, default=Path("artifacts"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = generate_all_plots(
        dataset=args.dataset,
        processed_root=args.processed_root,
        artifacts_root=args.artifacts_root,
        results_dir=args.results_dir,
        seed=args.seed,
    )
    for p in paths:
        print(f"Saved: {p}")


if __name__ == "__main__":
    main()
