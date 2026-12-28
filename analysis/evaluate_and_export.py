"""Statistical audit: paired bootstrap CIs & BH-FDR, 1-calibration, Friedman/Nemenyi, and LaTeX tables."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcga.metrics import (  # noqa: E402
    concordance_index,
    hosmer_lemeshow_1cal,
    interpolate_survival_grid,
    logrank_test,
    univariate_cox_hr,
)
from tcga.models import ALL_MODEL_NAMES, MODEL_LAYERS  # noqa: E402

# Exact two-tailed Nemenyi critical values q_{0.05} (Demsar, JMLR 2006, Table 5).
NEMENYI_Q05 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
    7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268,
}


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjustment preserving NaNs."""
    p = np.asarray(pvals, dtype=np.float64)
    out = np.full_like(p, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    if valid.size == 0:
        return out
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    m = float(ranked.size)
    adj = ranked * m / np.arange(1.0, m + 1.0)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    inv = np.empty_like(adj)
    inv[order] = adj
    out[valid] = inv
    return out


def paired_bootstrap_c_diff(
    times: np.ndarray,
    events: np.ndarray,
    risk_a: np.ndarray,
    risk_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired bootstrap CI for C(a) and two-sided p-value for C(a) - C(b)."""
    rng = np.random.default_rng(seed)
    n = times.size
    c_a = concordance_index(times, risk_a, events)
    c_b = concordance_index(times, risk_b, events)
    obs_diff = c_a - c_b

    boot_a, diffs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if np.sum(events[idx]) < 2:
            continue
        ca = concordance_index(times[idx], risk_a[idx], events[idx])
        cb = concordance_index(times[idx], risk_b[idx], events[idx])
        if not (np.isnan(ca) or np.isnan(cb)):
            boot_a.append(ca)
            diffs.append(ca - cb)

    if len(diffs) < 20:
        return {"c_a": c_a, "ci_lo": np.nan, "ci_hi": np.nan, "delta": obs_diff, "p_val": np.nan}

    diffs_arr = np.asarray(diffs)
    p_two = 2.0 * min(float(np.mean(diffs_arr <= 0.0)), float(np.mean(diffs_arr >= 0.0)))
    return {
        "c_a": float(c_a),
        "ci_lo": float(np.quantile(boot_a, 0.025)),
        "ci_hi": float(np.quantile(boot_a, 0.975)),
        "delta": float(obs_diff),
        "p_val": float(min(1.0, p_two)),
    }


def _eval_1cal_from_df(df: pd.DataFrame, n_bins: int = 4) -> Tuple[float, float]:
    surv_cols = [f"surv_{k}" for k in range(n_bins)]
    time_cols = [f"bin_t_{k}" for k in range(n_bins)]
    if not all(c in df.columns for c in surv_cols + time_cols):
        return float("nan"), float("nan")
    times = df["time"].to_numpy(dtype=np.float64)
    events = df["event"].to_numpy(dtype=np.int64)
    ev_times = times[events == 1]
    if ev_times.size < 10:
        return float("nan"), float("nan")
    t_star = float(np.median(ev_times))
    s_star = interpolate_survival_grid(
        df[time_cols].to_numpy(dtype=np.float64),
        df[surv_cols].to_numpy(dtype=np.float64),
        np.array([t_star]),
    )[:, 0]
    res = hosmer_lemeshow_1cal(times, events, s_star, t_star=t_star)
    return float(res["ece"]), float(res["p_value"])


def _format_cell(val: float, best: float, second: float, lower_is_better: bool = False) -> str:
    if np.isnan(val):
        return "--"
    txt = f"{val:.3f}"
    if np.isclose(val, best, atol=1e-4):
        return rf"\textbf{{{txt}}}"
    if np.isclose(val, second, atol=1e-4):
        return rf"\underline{{{txt}}}"
    return txt


def compute_friedman_nemenyi(pivot_df: pd.DataFrame) -> Dict[str, object]:
    """Compute Friedman omnibus test and Nemenyi Critical Difference across cohorts."""
    clean = pivot_df.dropna(axis=0, how="any")
    n_cohorts, k_models = clean.shape
    if n_cohorts < 2 or k_models < 3:
        return {"n_cohorts": n_cohorts, "k_models": k_models, "chi2": np.nan, "p_value": np.nan, "cd": np.nan, "avg_ranks": {}}

    # Higher C-index = rank 1.
    ranks = np.vstack([rankdata(-row) for row in clean.to_numpy()])
    avg_ranks = dict(zip(clean.columns, ranks.mean(axis=0)))
    stat, p_val = friedmanchisquare(*[clean[col].to_numpy() for col in clean.columns])
    q_alpha = NEMENYI_Q05.get(k_models, 3.164)
    cd = q_alpha * np.sqrt(k_models * (k_models + 1) / (6.0 * n_cohorts))
    return {
        "n_cohorts": int(n_cohorts),
        "k_models": int(k_models),
        "chi2": float(stat),
        "p_value": float(p_val),
        "cd": float(cd),
        "avg_ranks": {k: float(v) for k, v in avg_ranks.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Statistical audit and LaTeX table export.")
    parser.add_argument("--patient-dir", type=Path, required=True, help="Output dir for split_mode=patient.")
    parser.add_argument("--tss-dir", type=Path, default=None, help="Optional output dir for split_mode=site_preserved.")
    parser.add_argument("--endpoint", default="OS")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--out-dir", type=Path, default=Path("paper_artifacts/tables"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.patient_dir / "benchmark_summary.csv"
    df = pd.read_csv(summary_path)
    if "layer" not in df.columns:
        df["layer"] = df["model"].map(MODEL_LAYERS)

    # Merge optional site_preserved TSS results to compute Delta_TSS.
    if args.tss_dir is not None and (args.tss_dir / "benchmark_summary.csv").exists():
        tss_df = pd.read_csv(args.tss_dir / "benchmark_summary.csv")[["cohort", "model", "mean_c_index", "oof_c_index"]]
        tss_df = tss_df.rename(columns={"mean_c_index": "tss_mean_c", "oof_c_index": "tss_oof_c"})
        df = df.merge(tss_df, on=["cohort", "model"], how="left")
        df["delta_tss"] = df["oof_c_index"] - df["tss_oof_c"]
    else:
        df["tss_oof_c"] = np.nan
        df["delta_tss"] = np.nan

    if "ext_ensemble_c_index" in df.columns:
        df["delta_transfer"] = df["oof_c_index"] - df["ext_ensemble_c_index"]
    else:
        df["ext_ensemble_c_index"] = np.nan
        df["delta_transfer"] = np.nan

    # Per-cohort paired bootstrap against 1A (mean_cox) and 1B (abmil) + 1-calibration + KM log-rank.
    audit_rows: List[Dict[str, object]] = []
    for cohort in sorted(df["cohort"].unique()):
        c_dir = args.patient_dir / cohort / f"{args.endpoint}_patient"
        oof_cache: Dict[str, pd.DataFrame] = {}
        ext_cache: Dict[str, pd.DataFrame] = {}

        for m in ALL_MODEL_NAMES:
            p_oof = c_dir / m / "oof_predictions.csv"
            if p_oof.exists():
                oof_cache[m] = pd.read_csv(p_oof).sort_values("patient_id").reset_index(drop=True)
            ext_files = list((c_dir / m).glob("external_*_predictions.csv"))
            if ext_files:
                ext_cache[m] = pd.read_csv(ext_files[0]).sort_values("patient_id").reset_index(drop=True)

        for m, m_df in oof_cache.items():
            times = m_df["time"].to_numpy(dtype=np.float64)
            events = m_df["event"].to_numpy(dtype=np.int64)
            risk = m_df["risk_z"].to_numpy(dtype=np.float64)
            grp = m_df["risk_high"].to_numpy(dtype=np.int64) if "risk_high" in m_df.columns else (risk >= np.median(risk)).astype(int)

            _, lr_p = logrank_test(times, events, grp)
            hr, hr_lo, hr_hi = univariate_cox_hr(times, events, grp)
            ece, cal_p = _eval_1cal_from_df(m_df)

            b_cox = (
                paired_bootstrap_c_diff(times, events, risk, oof_cache["mean_cox"]["risk_z"].to_numpy(), n_boot=args.n_boot)
                if "mean_cox" in oof_cache and m != "mean_cox"
                else {"c_a": concordance_index(times, risk, events), "ci_lo": np.nan, "ci_hi": np.nan, "delta": 0.0, "p_val": np.nan}
            )
            b_ab = (
                paired_bootstrap_c_diff(times, events, risk, oof_cache["abmil"]["risk_z"].to_numpy(), n_boot=args.n_boot)
                if "abmil" in oof_cache and m != "abmil"
                else {"delta": 0.0, "p_val": np.nan}
            )

            row: Dict[str, object] = {
                "cohort": cohort,
                "layer": MODEL_LAYERS.get(m, ""),
                "model": m,
                "oof_c": b_cox["c_a"],
                "oof_ci_lo": b_cox["ci_lo"],
                "oof_ci_hi": b_cox["ci_hi"],
                "delta_vs_cox": b_cox["delta"],
                "p_vs_cox": b_cox["p_val"],
                "delta_vs_abmil": b_ab["delta"],
                "p_vs_abmil": b_ab["p_val"],
                "oof_1cal_ece": ece,
                "oof_1cal_p": cal_p,
                "oof_logrank_p": lr_p,
                "oof_hr": hr,
                "oof_hr_lo": hr_lo,
                "oof_hr_hi": hr_hi,
            }

            if m in ext_cache:
                edf = ext_cache[m]
                et = edf["time"].to_numpy(dtype=np.float64)
                ee = edf["event"].to_numpy(dtype=np.int64)
                er = edf["ensemble_risk_z"].to_numpy(dtype=np.float64)
                eg = edf["risk_high"].to_numpy(dtype=np.int64) if "risk_high" in edf.columns else (er >= 0.0).astype(int)
                _, elr_p = logrank_test(et, ee, eg)
                ehr, ehr_lo, ehr_hi = univariate_cox_hr(et, ee, eg)
                eece, ecal_p = _eval_1cal_from_df(edf)
                eb_cox = (
                    paired_bootstrap_c_diff(et, ee, er, ext_cache["mean_cox"]["ensemble_risk_z"].to_numpy(), n_boot=args.n_boot)
                    if "mean_cox" in ext_cache and m != "mean_cox"
                    else {"c_a": concordance_index(et, er, ee), "ci_lo": np.nan, "ci_hi": np.nan, "delta": 0.0, "p_val": np.nan}
                )
                row.update({
                    "ext_c": eb_cox["c_a"],
                    "ext_ci_lo": eb_cox["ci_lo"],
                    "ext_ci_hi": eb_cox["ci_hi"],
                    "ext_delta_vs_cox": eb_cox["delta"],
                    "ext_p_vs_cox": eb_cox["p_val"],
                    "ext_1cal_ece": eece,
                    "ext_1cal_p": ecal_p,
                    "ext_logrank_p": elr_p,
                    "ext_hr": ehr,
                    "ext_hr_lo": ehr_lo,
                    "ext_hr_hi": ehr_hi,
                })
            audit_rows.append(row)

    audit_df = pd.DataFrame(audit_rows)
    if not audit_df.empty:
        audit_df["q_vs_cox"] = benjamini_hochberg(audit_df["p_vs_cox"].to_numpy())
        audit_df["q_vs_abmil"] = benjamini_hochberg(audit_df["p_vs_abmil"].to_numpy())
        if "ext_p_vs_cox" in audit_df.columns:
            audit_df["ext_q_vs_cox"] = benjamini_hochberg(audit_df["ext_p_vs_cox"].to_numpy())
        audit_df.to_csv(args.out_dir / "statistical_audit.csv", index=False)

    # Friedman + Nemenyi across cohorts (Internal OOF and Zero-Shot External CPTAC).
    piv_oof = df.pivot(index="cohort", columns="model", values="oof_c_index")
    fn_oof = compute_friedman_nemenyi(piv_oof)
    piv_ext = df.dropna(subset=["ext_ensemble_c_index"]).pivot(index="cohort", columns="model", values="ext_ensemble_c_index")
    fn_ext = compute_friedman_nemenyi(piv_ext) if not piv_ext.empty else {}
    (args.out_dir / "friedman_nemenyi.json").write_text(
        json.dumps({"internal_oof": fn_oof, "external_cptac": fn_ext}, indent=2), encoding="utf-8"
    )

    # Export Table 2 (LaTeX): Pan-TCGA OOF C-index + Mean + Mean External CPTAC + Delta_transfer.
    cohorts = sorted(df["cohort"].unique())
    models_present = [m for m in ALL_MODEL_NAMES if m in set(df["model"])]
    best_per_c, second_per_c = {}, {}
    for c in cohorts:
        vals = sorted(piv_oof.loc[c].dropna().unique(), reverse=True)
        best_per_c[c] = vals[0] if len(vals) >= 1 else np.nan
        second_per_c[c] = vals[1] if len(vals) >= 2 else np.nan

    header_c = " & ".join(c.replace("TCGA-", "") for c in cohorts)
    tex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Pan-TCGA internal out-of-fold (OOF) Harrell's C-index across all three model layers, plus mean zero-shot CPTAC ensemble C-index and transfer drop ($\Delta_{\text{transfer}} = C_{\text{TCGA}} - C_{\text{CPTAC}}$). Best in \textbf{bold}, second-best \underline{underlined}.}",
        r"\label{tab:main_cindex}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{ll" + "c" * len(cohorts) + r"ccc}",
        r"\toprule",
        rf"Layer & Model & {header_c} & Mean TCGA & Mean CPTAC & $\Delta_{{\text{{transfer}}}}$ \\",
        r"\midrule",
    ]
    prev_grp = ""
    for m in models_present:
        layer = MODEL_LAYERS[m]
        if prev_grp and layer[0] != prev_grp:
            tex.append(r"\midrule")
        prev_grp = layer[0]
        sub_m = df[df["model"] == m]
        cells = [_format_cell(float(piv_oof.loc[c, m]) if c in piv_oof.index else np.nan, best_per_c[c], second_per_c[c]) for c in cohorts]
        mean_tcga = float(sub_m["oof_c_index"].mean())
        mean_ext = float(sub_m["ext_ensemble_c_index"].mean())
        mean_drop = float(sub_m["delta_transfer"].mean())
        ext_str = f"{mean_ext:.3f}" if not np.isnan(mean_ext) else "--"
        drop_str = f"{mean_drop:+.3f}" if not np.isnan(mean_drop) else "--"
        tex.append(f"{layer} & \\texttt{{{m.replace('_', r'\_')}}} & " + " & ".join(cells) + f" & {mean_tcga:.3f} & {ext_str} & {drop_str} \\\\")
    tex.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (args.out_dir / "table2_main_cindex.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # Export Table 3 (LaTeX): Calibration (Uno C, IBS, 1-Cal ECE) & Compute Efficiency Summary.
    eff = df.groupby(["layer", "model"], as_index=False).agg(
        n_params=("n_params", "median"),
        oof_uno=("oof_uno_c", "mean"),
        oof_ibs=("oof_ibs", "mean"),
        ext_uno=("ext_uno_c", "mean"),
        ext_ibs=("ext_ibs", "mean"),
        train_sec=("train_time_sec", "mean"),
        infer_ms=("infer_ms_per_slide", "mean"),
    )
    if not audit_df.empty:
        cal_agg = audit_df.groupby("model", as_index=False).agg(oof_ece=("oof_1cal_ece", "mean"))
        eff = eff.merge(cal_agg, on="model", how="left")
    else:
        eff["oof_ece"] = np.nan
    eff["order"] = eff["model"].map({m: i for i, m in enumerate(ALL_MODEL_NAMES)})
    eff = eff.sort_values("order").drop(columns=["order"])
    eff.to_csv(args.out_dir / "table3_calibration_efficiency.csv", index=False)

    tex3 = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Macro-averaged censoring-adjusted discrimination (Uno's C), probabilistic calibration (IPCW IBS and 1-calibration ECE), and 16\,GB Apple Silicon efficiency across cohorts.}",
        r"\label{tab:cal_eff}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Layer & Model & Params & TCGA Uno C & TCGA IBS $\downarrow$ & 1-Cal ECE $\downarrow$ & CPTAC IBS $\downarrow$ & Train (s/cohort) & Infer (ms/slide) \\",
        r"\midrule",
    ]
    for r in eff.itertuples(index=False):
        fmt = lambda v, f=".3f": f"{v:{f}}" if not np.isnan(v) else "--"
        tex3.append(
            f"{r.layer} & \\texttt{{{r.model.replace('_', r'\_')}}} & {int(r.n_params):,} & "
            f"{fmt(r.oof_uno)} & {fmt(r.oof_ibs)} & {fmt(r.oof_ece)} & {fmt(r.ext_ibs)} & "
            f"{fmt(r.train_sec, '.1f')} & {fmt(r.infer_ms, '.1f')} \\\\"
        )
    tex3.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (args.out_dir / "table3_calibration_efficiency.tex").write_text("\n".join(tex3) + "\n", encoding="utf-8")

    print("Friedman-Nemenyi (Internal OOF):", json.dumps(fn_oof, indent=2))
    print("Friedman-Nemenyi (External CPTAC):", json.dumps(fn_ext, indent=2))
    print(f"Saved audit CSVs and LaTeX tables to {args.out_dir}")


if __name__ == "__main__":
    main()
