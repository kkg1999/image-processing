"""Generate Table 1: TCGA & CPTAC cohort clinical and slide statistics (CSV + LaTeX)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np
import pandas as pd


def _summarize_manifest(manifest_path: Path, cohort_label: str, source: str) -> Dict[str, object]:
    df = pd.read_csv(manifest_path)
    times = df["time"].to_numpy(dtype=np.float64)
    events = df["event"].to_numpy(dtype=np.int64)

    patch_counts: List[int] = []
    for lp in df["local_paths"]:
        total = 0
        for p in str(lp).split("|"):
            path = Path(p)
            if path.exists():
                with h5py.File(path, "r") as handle:
                    total += int(handle["features"].shape[0])
        if total > 0:
            patch_counts.append(total)

    p_med = float(np.median(patch_counts)) if patch_counts else float("nan")
    p_q25, p_q75 = (np.quantile(patch_counts, [0.25, 0.75]) if patch_counts else (float("nan"), float("nan")))
    t_med = float(np.median(times))
    t_q25, t_q75 = np.quantile(times, [0.25, 0.75])

    return {
        "source": source,
        "cohort": cohort_label,
        "patients": int(len(df)),
        "slides": int(df["n_slides"].sum()),
        "events": int(events.sum()),
        "censoring_pct": 100.0 * (1.0 - float(events.mean())),
        "tss_sites": int(df["tss"].nunique()) if source == "TCGA" else 0,
        "median_followup_days": t_med,
        "followup_iqr": f"{t_med:.0f} ({t_q25:.0f}--{t_q75:.0f})",
        "patches_iqr": f"{p_med:.0f} ({p_q25:.0f}--{p_q75:.0f})" if patch_counts else "N/A",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Table 1 cohort summary.")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--endpoint", default="OS")
    parser.add_argument("--split-mode", default="patient")
    parser.add_argument("--out-dir", type=Path, default=Path("paper_artifacts/tables"))
    args = parser.parse_args()

    rows: List[Dict[str, object]] = []
    for cohort_dir in sorted(args.results_dir.glob("TCGA-*")):
        sub = cohort_dir / f"{args.endpoint}_{args.split_mode}"
        tcga_m = sub / "tcga_manifest.csv"
        if tcga_m.exists():
            rows.append(_summarize_manifest(tcga_m, cohort_dir.name, "TCGA"))
        for ext_m in sorted(sub.glob("CPTAC_*_external_manifest.csv")):
            cptac_name = ext_m.name.replace("_external_manifest.csv", "")
            rows.append(_summarize_manifest(ext_m, cptac_name, "CPTAC"))

    df = pd.DataFrame(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out_dir / "table1_cohorts.csv", index=False)

    tex_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Summary of TCGA training/CV cohorts and matched zero-shot CPTAC external validation cohorts (CONCH v1.5 features).}",
        r"\label{tab:cohorts}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrcc}",
        r"\toprule",
        r"Source & Cohort & Patients & Slides & Events & Cens.\ (\%) & TSS Sites & Median Follow-up, d (IQR) & Patches/Patient (IQR) \\",
        r"\midrule",
    ]
    for r in df.itertuples(index=False):
        tss_str = str(r.tss_sites) if r.source == "TCGA" else "--"
        cohort_tex = str(r.cohort).replace("_", r"\_")
        tex_lines.append(
            f"{r.source} & {cohort_tex} & {r.patients} & {r.slides} & {r.events} & "
            f"{r.censoring_pct:.1f} & {tss_str} & {r.followup_iqr} & {r.patches_iqr} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}}", r"\end{table}"])
    (args.out_dir / "table1_cohorts.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(df[["source", "cohort", "patients", "slides", "events", "censoring_pct", "tss_sites"]].to_string(index=False))
    print(f"Saved Table 1 to {args.out_dir}")


if __name__ == "__main__":
    main()
