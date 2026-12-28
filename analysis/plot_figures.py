"""Generate publication-quality Figures 1-6 (vector PDF + 300-DPI PNG)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcga.metrics import (  # noqa: E402
    hosmer_lemeshow_1cal,
    interpolate_survival_grid,
    ipcw_brier_scores,
    kaplan_meier_curve,
    logrank_test,
    univariate_cox_hr,
)
from tcga.models import ALL_MODEL_NAMES, MODEL_LAYERS  # noqa: E402

LAYER_COLORS = {"1": "#4C72B0", "2": "#DD8452", "3": "#55A868"}
LAYER_NAMES = {"1": "Layer 1: Basic", "2": "Layer 2: TCGA WSI", "3": "Layer 3: Cross-Domain"}

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_fig1_heatmap(df: pd.DataFrame, out_dir: Path) -> None:
    """Figure 1: Side-by-side Internal TCGA OOF & Zero-Shot CPTAC C-index heatmaps."""
    models = [m for m in ALL_MODEL_NAMES if m in set(df["model"])]
    piv_int = df.pivot(index="model", columns="cohort", values="oof_c_index").reindex(models)
    piv_int["Mean"] = piv_int.mean(axis=1)

    has_ext = "ext_ensemble_c_index" in df.columns and df["ext_ensemble_c_index"].notna().any()
    n_cols = 2 if has_ext else 1
    fig, axes = plt.subplots(1, n_cols, figsize=(7.0 * n_cols, 4.8), sharey=True)
    if n_cols == 1:
        axes = [axes]

    panels = [("Internal TCGA (5-Fold OOF C-index)", piv_int)]
    if has_ext:
        piv_ext = df.dropna(subset=["ext_ensemble_c_index"]).pivot(
            index="model", columns="ext_cohort", values="ext_ensemble_c_index"
        ).reindex(models)
        piv_ext["Mean"] = piv_ext.mean(axis=1)
        panels.append(("Zero-Shot External CPTAC (Ensemble C-index)", piv_ext))

    for ax, (title, mat) in zip(axes, panels):
        vals = mat.to_numpy(dtype=np.float64)
        vmin, vmax = max(0.45, float(np.nanmin(vals))), min(0.85, float(np.nanmax(vals)))
        im = ax.imshow(vals, cmap="YlGnBu", aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(range(mat.shape[1]))
        ax.set_xticklabels([c.replace("TCGA-", "").replace("CPTAC_", "") for c in mat.columns], rotation=35, ha="right")
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([f"[{MODEL_LAYERS[m]}] {m}" for m in models])
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if not np.isnan(vals[i, j]):
                    txt_col = "white" if vals[i, j] > 0.5 * (vmin + vmax) + 0.04 else "black"
                    ax.text(j, i, f"{vals[i, j]:.3f}", ha="center", va="center", color=txt_col, fontsize=7.5)
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)

    fig.tight_layout()
    _save(fig, out_dir, "fig1_heatmap_cindex")


def plot_fig2_domain_shift(df: pd.DataFrame, tss_df: pd.DataFrame | None, out_dir: Path) -> None:
    """Figure 2: Domain-shift slope plot (TCGA Patient CV -> TSS Site-Preserved -> CPTAC)."""
    models = [m for m in ALL_MODEL_NAMES if m in set(df["model"])]
    paired = df.dropna(subset=["ext_ensemble_c_index"]) if "ext_ensemble_c_index" in df.columns else df
    if paired.empty:
        return

    stages = ["TCGA (Patient CV)"]
    xs = [0]
    series: Dict[str, List[float]] = {m: [float(paired[paired["model"] == m]["oof_c_index"].mean())] for m in models}

    if tss_df is not None and not tss_df.empty:
        stages.append("TCGA (Site-Preserved TSS)")
        xs.append(len(xs))
        tss_sub = tss_df[tss_df["cohort"].isin(paired["cohort"].unique())]
        for m in models:
            series[m].append(float(tss_sub[tss_sub["model"] == m]["oof_c_index"].mean()))

    if "ext_ensemble_c_index" in paired.columns and paired["ext_ensemble_c_index"].notna().any():
        stages.append("Zero-Shot CPTAC")
        xs.append(len(xs))
        for m in models:
            series[m].append(float(paired[paired["model"] == m]["ext_ensemble_c_index"].mean()))

    if len(stages) < 2:
        return

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for m in models:
        grp = MODEL_LAYERS[m][0]
        ax.plot(xs, series[m], marker="o", linewidth=1.8, color=LAYER_COLORS[grp], alpha=0.88)
        ax.text(xs[-1] + 0.05, series[m][-1], f"[{MODEL_LAYERS[m]}] {m}", va="center", fontsize=7.8, color=LAYER_COLORS[grp])

    ax.axhline(0.5, linestyle="--", color="gray", linewidth=0.9, label="Random (0.50)")
    ax.set_xticks(xs)
    ax.set_xticklabels(stages, fontweight="bold")
    ax.set_xlim(-0.15, xs[-1] + 0.55)
    ax.set_ylabel("Macro-Averaged C-index (Matched Cohorts)")
    ax.set_title("Generalization Under Hospital Batch Shift & Zero-Shot CPTAC Transfer", fontweight="bold")
    handles = [plt.Line2D([0], [0], color=LAYER_COLORS[k], lw=2, label=LAYER_NAMES[k]) for k in ("1", "2", "3")]
    ax.legend(handles=handles, loc="lower left", frameon=False)
    fig.tight_layout()
    _save(fig, out_dir, "fig2_domain_shift_slope")


def plot_fig3_critical_difference(fn_json: Path, out_dir: Path) -> None:
    """Figure 3: Friedman-Nemenyi Critical Difference (CD) diagram."""
    if not fn_json.exists():
        return
    data = json.loads(fn_json.read_text(encoding="utf-8"))
    panels = [(k, v) for k, v in [("Internal TCGA OOF", data.get("internal_oof", {})), ("Zero-Shot CPTAC", data.get("external_cptac", {}))] if v and v.get("avg_ranks")]
    if not panels:
        return

    fig, axes = plt.subplots(len(panels), 1, figsize=(8.2, 2.7 * len(panels)))
    if len(panels) == 1:
        axes = [axes]

    for ax, (title, res) in zip(axes, panels):
        ranks = sorted(res["avg_ranks"].items(), key=lambda kv: kv[1])
        k = len(ranks)
        cd = float(res["cd"])
        p_val = float(res["p_value"])

        ax.set_xlim(k + 0.5, 0.5)  # Rank 1 (best) on the right
        ax.set_ylim(0, 1.0)
        ax.axis("off")

        y_axis = 0.72
        ax.plot([1, k], [y_axis, y_axis], color="black", lw=1.2)
        for r in range(1, k + 1):
            ax.plot([r, r], [y_axis - 0.03, y_axis + 0.03], color="black", lw=1.0)
            ax.text(r, y_axis + 0.06, str(r), ha="center", va="bottom", fontsize=8)

        # CD bar on upper left.
        cd_start = k - 0.2
        cd_end = max(1.0, cd_start - cd)
        ax.plot([cd_start, cd_end], [0.92, 0.92], color="#C44E52", lw=2.2)
        ax.plot([cd_start, cd_start], [0.89, 0.95], color="#C44E52", lw=1.5)
        ax.plot([cd_end, cd_end], [0.89, 0.95], color="#C44E52", lw=1.5)
        ax.text(0.5 * (cd_start + cd_end), 0.95, f"CD = {cd:.2f} (Friedman p={p_val:.3g})", ha="center", va="bottom", fontsize=8, color="#C44E52")
        ax.text(0.5 * (1 + k), 0.96, title, ha="center", va="bottom", fontweight="bold", fontsize=9.5)

        half = (k + 1) // 2
        for idx, (m, rk) in enumerate(ranks):
            color = LAYER_COLORS[MODEL_LAYERS[m][0]]
            if idx < half:
                y_txt = 0.55 - idx * 0.11
                x_txt = 0.75
                ha = "left"
            else:
                y_txt = 0.55 - (idx - half) * 0.11
                x_txt = k + 0.25
                ha = "right"
            ax.plot([rk, rk, x_txt], [y_axis, y_txt, y_txt], color=color, lw=1.1)
            ax.text(x_txt, y_txt, f" [{MODEL_LAYERS[m]}] {m} ({rk:.2f}) ", ha=ha, va="center", fontsize=8, color=color)

        # Draw maximal cliques (groups within CD).
        names = [m for m, _ in ranks]
        vals = [rk for _, rk in ranks]
        cliques = []
        for i in range(k):
            j = i
            while j + 1 < k and vals[j + 1] - vals[i] < cd:
                j += 1
            if j > i:
                if not cliques or j > cliques[-1][1]:
                    cliques.append((i, j))
        for c_idx, (i, j) in enumerate(cliques):
            y_bar = y_axis - 0.06 - c_idx * 0.035
            ax.plot([vals[i], vals[j]], [y_bar, y_bar], color="black", lw=2.6)

    fig.tight_layout()
    _save(fig, out_dir, "fig3_critical_difference")


def plot_fig4_km_stratification(df: pd.DataFrame, results_dir: Path, endpoint: str, cohort: str, out_dir: Path) -> None:
    """Figure 4: Kaplan-Meier curves + number-at-risk table for top model per Layer (1, 2, 3)."""
    sub = df[df["cohort"] == cohort]
    use_ext = "ext_ensemble_c_index" in sub.columns and sub["ext_ensemble_c_index"].notna().any()
    score_col = "ext_ensemble_c_index" if use_ext else "oof_c_index"

    chosen = []
    for layer_num in ("1", "2", "3"):
        l_sub = sub[sub["layer"].astype(str).str.startswith(layer_num)].dropna(subset=[score_col])
        if not l_sub.empty:
            best_row = l_sub.sort_values(score_col, ascending=False).iloc[0]
            chosen.append((layer_num, str(best_row["model"])))

    if not chosen:
        return

    fig, axes = plt.subplots(1, len(chosen), figsize=(4.5 * len(chosen), 4.4), sharey=True)
    if len(chosen) == 1:
        axes = [axes]

    for ax, (layer_num, m) in zip(axes, chosen):
        m_dir = results_dir / cohort / f"{endpoint}_patient" / m
        if use_ext:
            p_file = next(m_dir.glob("external_*_predictions.csv"), None)
            title_src = f"CPTAC ({cohort.replace('TCGA-', '')})"
        else:
            p_file = m_dir / "oof_predictions.csv"
            title_src = f"{cohort} OOF"
        if p_file is None or not p_file.exists():
            continue

        pdf = pd.read_csv(p_file)
        times = pdf["time"].to_numpy(dtype=np.float64) / 365.25  # years
        events = pdf["event"].to_numpy(dtype=np.int64)
        grp = pdf["risk_high"].to_numpy(dtype=np.int64)

        _, lr_p = logrank_test(times, events, grp)
        hr, hr_lo, hr_hi = univariate_cox_hr(times, events, grp)

        for val, lbl, col in [(0, "Low Risk", "#2B6CB0"), (1, "High Risk", "#C53030")]:
            mask = grp == val
            t_km, s_km, se_km, _ = kaplan_meier_curve(times[mask], events[mask])
            ax.step(t_km, s_km, where="post", color=col, lw=2.0, label=f"{lbl} (n={int(mask.sum())})")
            ax.fill_between(
                t_km, np.clip(s_km - 1.96 * se_km, 0, 1), np.clip(s_km + 1.96 * se_km, 0, 1),
                step="post", color=col, alpha=0.14
            )

        ax.set_title(f"[{MODEL_LAYERS[m]}] {m}\n{title_src}", fontweight="bold")
        ax.set_xlabel("Time (Years)")
        ax.set_ylim(-0.02, 1.05)
        ax.legend(loc="upper right", frameon=False)
        ax.text(
            0.04, 0.06,
            f"Log-rank p = {lr_p:.3g}\nHR = {hr:.2f} ({hr_lo:.2f}–{hr_hi:.2f})",
            transform=ax.transAxes, fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.9),
        )

        # Number-at-risk annotations below x-axis ticks.
        ticks = ax.get_xticks()
        ticks = ticks[(ticks >= 0) & (ticks <= np.max(times) * 1.05)]
        for t_tick in ticks:
            n_lo = int(np.sum((times >= t_tick) & (grp == 0)))
            n_hi = int(np.sum((times >= t_tick) & (grp == 1)))
            ax.text(t_tick, -0.22, f"{n_lo}\n{n_hi}", ha="center", va="top", fontsize=7.2, transform=ax.get_xaxis_transform())
        if ax is axes[0]:
            ax.text(-0.18, -0.22, "Low\nHigh", ha="right", va="top", fontsize=7.2, fontweight="bold", transform=ax.transAxes)

    axes[0].set_ylabel("Overall Survival Probability")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.25)
    _save(fig, out_dir, f"fig4_km_{cohort.lower()}")


def plot_fig5_calibration_brier(results_dir: Path, endpoint: str, cohort: str, out_dir: Path) -> None:
    """Figure 5: 1-Calibration reliability curve + Time-dependent IPCW Brier Score."""
    models_to_show = ["mean_cox", "abmil", "histokernel", "acmil", "wikg", "litept"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3))
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.0, label="Perfect")

    for m in models_to_show:
        p_oof = results_dir / cohort / f"{endpoint}_patient" / m / "oof_predictions.csv"
        if not p_oof.exists():
            continue
        df = pd.read_csv(p_oof)
        if "surv_0" not in df.columns:
            continue

        times = df["time"].to_numpy(dtype=np.float64)
        events = df["event"].to_numpy(dtype=np.int64)
        ev_times = times[events == 1]
        if ev_times.size < 10:
            continue

        t_star = float(np.median(ev_times))
        t_cols = [f"bin_t_{k}" for k in range(4)]
        s_cols = [f"surv_{k}" for k in range(4)]

        # 1-Calibration curve at median event time.
        s_star = interpolate_survival_grid(df[t_cols].to_numpy(), df[s_cols].to_numpy(), np.array([t_star]))[:, 0]
        cal = hosmer_lemeshow_1cal(times, events, s_star, t_star=t_star)
        if cal["pred_surv_bins"]:
            ax1.plot(cal["pred_surv_bins"], cal["obs_surv_bins"], marker="o", lw=1.6, label=f"{m} (ECE={cal['ece']:.3f})")

        # Time-dependent Brier score curve.
        grid = np.linspace(float(np.quantile(ev_times, 0.10)), float(np.quantile(ev_times, 0.85)), 25)
        s_grid = interpolate_survival_grid(df[t_cols].to_numpy(), df[s_cols].to_numpy(), grid)
        vt, bs = ipcw_brier_scores(times, events, times, events, s_grid, grid)
        if vt.size > 1:
            ax2.plot(vt / 365.25, bs, lw=1.6, label=m)

    ax1.set_title(f"1-Calibration at Median Event Time ({cohort})", fontweight="bold")
    ax1.set_xlabel("Mean Predicted Survival Probability")
    ax1.set_ylabel("Observed KM Survival Probability")
    ax1.legend(frameon=False, fontsize=7.5)

    ax2.axhline(0.25, linestyle="--", color="gray", lw=0.9, label="Uninformative (0.25)")
    ax2.set_title(f"Time-Dependent IPCW Brier Score ({cohort})", fontweight="bold")
    ax2.set_xlabel("Follow-up Time (Years)")
    ax2.set_ylabel("Brier Score (Lower is Better)")
    ax2.legend(frameon=False, fontsize=7.5)

    fig.tight_layout()
    _save(fig, out_dir, f"fig5_calibration_brier_{cohort.lower()}")


def plot_fig6_pareto(df: pd.DataFrame, out_dir: Path) -> None:
    """Figure 6: Compute Efficiency Pareto Frontier (C-index vs. Inference ms/slide)."""
    if "infer_ms_per_slide" not in df.columns or df["infer_ms_per_slide"].isna().all():
        return
    has_ext = "ext_ensemble_c_index" in df.columns and df["ext_ensemble_c_index"].notna().any()
    y_col = "ext_ensemble_c_index" if has_ext else "oof_c_index"
    agg = df.groupby(["layer", "model"], as_index=False).agg(
        y_val=(y_col, "mean"),
        infer_ms=("infer_ms_per_slide", "mean"),
        n_params=("n_params", "median"),
    ).dropna()

    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    for r in agg.itertuples(index=False):
        grp = str(r.layer)[0]
        size = max(40.0, np.sqrt(max(1.0, float(r.n_params))) * 0.45)
        ax.scatter(r.infer_ms, r.y_val, s=size, color=LAYER_COLORS[grp], alpha=0.85, edgecolors="black", linewidths=0.7)
        ax.annotate(f"[{r.layer}] {r.model}", (r.infer_ms, r.y_val), xytext=(6, 4), textcoords="offset points", fontsize=8)

    ax.set_xscale("log")
    ax.set_xlabel("Full-Slide Inference Latency on 16 GB MacBook MPS (ms / slide, log scale)")
    ax.set_ylabel("Mean Zero-Shot CPTAC C-index" if has_ext else "Mean TCGA OOF C-index")
    ax.set_title("Accuracy vs. Inference Efficiency Frontier (Marker Size = Parameters)", fontweight="bold")
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=LAYER_COLORS[k], markersize=8, label=LAYER_NAMES[k]) for k in ("1", "2", "3")]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    fig.tight_layout()
    _save(fig, out_dir, "fig6_pareto_efficiency")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Figures 1-6 for the case study.")
    parser.add_argument("--patient-dir", type=Path, required=True)
    parser.add_argument("--tss-dir", type=Path, default=None)
    parser.add_argument("--tables-dir", type=Path, default=Path("paper_artifacts/tables"))
    parser.add_argument("--endpoint", default="OS")
    parser.add_argument("--focus-cohort", default="TCGA-LUAD", help="Cohort for KM & calibration showcase figures.")
    parser.add_argument("--out-dir", type=Path, default=Path("paper_artifacts/figures"))
    args = parser.parse_args()

    df = pd.read_csv(args.patient_dir / "benchmark_summary.csv")
    if "layer" not in df.columns:
        df["layer"] = df["model"].map(MODEL_LAYERS)
    tss_df = pd.read_csv(args.tss_dir / "benchmark_summary.csv") if (args.tss_dir and (args.tss_dir / "benchmark_summary.csv").exists()) else None

    plot_fig1_heatmap(df, args.out_dir)
    plot_fig2_domain_shift(df, tss_df, args.out_dir)
    plot_fig3_critical_difference(args.tables_dir / "friedman_nemenyi.json", args.out_dir)
    plot_fig4_km_stratification(df, args.patient_dir, args.endpoint, args.focus_cohort, args.out_dir)
    plot_fig5_calibration_brier(args.patient_dir, args.endpoint, args.focus_cohort, args.out_dir)
    plot_fig6_pareto(df, args.out_dir)
    print(f"Saved Figures 1-6 to {args.out_dir}")


if __name__ == "__main__":
    main()
