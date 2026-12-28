"""Figure 7 (2D spatial attention heatmaps + entropy) & Coordinate-Shuffle Ablation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tcga.config import select_device  # noqa: E402
from tcga.data import load_patient_bag  # noqa: E402
from tcga.losses import hazards_to_risk  # noqa: E402
from tcga.metrics import concordance_index  # noqa: E402
from tcga.models import build_deep_model  # noqa: E402


def _normalized_entropy(weights: np.ndarray) -> float:
    w = np.clip(weights, 1e-12, 1.0)
    w = w / np.sum(w)
    if w.size <= 1:
        return 0.0
    return float(-np.sum(w * np.log(w)) / np.log(float(w.size)))


@torch.no_grad()
def run_coord_shuffle_ablation(
    results_dir: Path,
    cohorts: List[str],
    endpoint: str,
    n_repeats: int,
    out_dir: Path,
    device: torch.device,
) -> None:
    """Test whether 2D spatial geometry genuinely drives PointMLP-2D and LitePT-2D."""
    rows = []
    rng = np.random.default_rng(42)

    for cohort in cohorts:
        c_dir = results_dir / cohort / f"{endpoint}_patient"
        ext_manifests = list(c_dir.glob("CPTAC_*_external_manifest.csv"))
        manifest_path = ext_manifests[0] if ext_manifests else c_dir / "tcga_manifest.csv"
        if not manifest_path.exists():
            continue
        manifest = pd.read_csv(manifest_path)
        bags = [load_patient_bag([Path(p) for p in str(lp).split("|")]) for lp in manifest["local_paths"]]
        times = manifest["time"].to_numpy(dtype=np.float64)
        events = manifest["event"].to_numpy(dtype=np.int64)

        for model_name in ("pointmlp", "litept"):
            m_dir = c_dir / model_name
            ckpt_path = m_dir / "fold_0" / "best_model.pt"
            if not ckpt_path.exists():
                continue

            # Evaluate all 5 folds cleanly (ensemble z-risk).
            intact_fold_z, shuf_fold_z = [], [[] for _ in range(n_repeats)]
            for fold in range(5):
                fp = m_dir / f"fold_{fold}" / "best_model.pt"
                if not fp.exists():
                    continue
                ckpt = torch.load(fp, map_location=device, weights_only=False)
                model = build_deep_model(model_name, in_dim=int(ckpt["in_dim"]), n_bins=4).to(device)
                model.load_state_dict(ckpt["model_state"])
                model.eval()
                mu = float(ckpt.get("train_risk_mean", 0.0))
                sd = max(float(ckpt.get("train_risk_std", 1.0)), 1e-8)

                intact_r = []
                for feats, coords in bags:
                    f_t = torch.from_numpy(feats).to(device, dtype=torch.float32)
                    c_t = torch.from_numpy(coords).to(device, dtype=torch.float32)
                    logits, _ = model(f_t, coords=c_t)
                    risk, _ = hazards_to_risk(logits)
                    intact_r.append((float(risk.item()) - mu) / sd)
                intact_fold_z.append(np.asarray(intact_r))

                for rep in range(n_repeats):
                    shuf_r = []
                    for feats, coords in bags:
                        perm = rng.permutation(coords.shape[0])
                        f_t = torch.from_numpy(feats).to(device, dtype=torch.float32)
                        c_t = torch.from_numpy(coords[perm]).to(device, dtype=torch.float32)
                        logits, _ = model(f_t, coords=c_t)
                        risk, _ = hazards_to_risk(logits)
                        shuf_r.append((float(risk.item()) - mu) / sd)
                    shuf_fold_z[rep].append(np.asarray(shuf_r))

            if not intact_fold_z:
                continue
            c_intact = concordance_index(times, np.mean(intact_fold_z, axis=0), events)
            c_shufs = [concordance_index(times, np.mean(sz, axis=0), events) for sz in shuf_fold_z]
            rows.append({
                "cohort": cohort,
                "eval_set": manifest_path.stem.replace("_manifest", ""),
                "model": model_name,
                "c_intact": float(c_intact),
                "c_shuffled_mean": float(np.mean(c_shufs)),
                "c_shuffled_std": float(np.std(c_shufs)),
                "delta_coord_drop": float(c_intact - np.mean(c_shufs)),
            })

    out_df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_dir / "coord_shuffle_ablation.csv", index=False)
    print("\n=== Coordinate-Shuffle Spatial Ablation ===")
    print(out_df.to_string(index=False))


@torch.no_grad()
def plot_fig7_spatial_attention(
    results_dir: Path,
    cohort: str,
    endpoint: str,
    out_dir: Path,
    device: torch.device,
) -> None:
    """Plot 2D spatial patch attention maps & compare attention entropy across MIL models."""
    c_dir = results_dir / cohort / f"{endpoint}_patient"
    ext_manifests = list(c_dir.glob("CPTAC_*_external_manifest.csv"))
    manifest_path = ext_manifests[0] if ext_manifests else c_dir / "tcga_manifest.csv"
    if not manifest_path.exists():
        return
    manifest = pd.read_csv(manifest_path)

    # Pick one representative high-risk (early death) and one low-risk (long survival) patient.
    dead = manifest[manifest["event"] == 1].sort_values("time")
    alive = manifest[manifest["event"] == 0].sort_values("time", ascending=False)
    if dead.empty or alive.empty:
        return
    samples = [("High-Risk (Early Event)", dead.iloc[0]), ("Low-Risk (Long Survival)", alive.iloc[0])]
    attn_models = ["abmil", "acmil", "wikg", "pointmlp"]

    # Compute mean normalized Shannon attention entropy across up to 30 patients.
    entropy_rows: List[Dict[str, object]] = []
    sample_sub = manifest.head(30)
    for m in attn_models:
        ckpt_p = c_dir / m / "fold_0" / "best_model.pt"
        if not ckpt_p.exists():
            continue
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        model = build_deep_model(m, in_dim=int(ckpt["in_dim"]), n_bins=4).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        ents = []
        for lp in sample_sub["local_paths"]:
            feats, coords = load_patient_bag([Path(p) for p in str(lp).split("|")])
            _, w = model(
                torch.from_numpy(feats).to(device, dtype=torch.float32),
                coords=torch.from_numpy(coords).to(device, dtype=torch.float32),
            )
            if w is not None:
                ents.append(_normalized_entropy(w.detach().cpu().numpy()))
        entropy_rows.append({"model": m, "mean_norm_entropy": float(np.mean(ents)), "std_norm_entropy": float(np.std(ents))})

    pd.DataFrame(entropy_rows).to_csv(out_dir / f"attention_entropy_{cohort.lower()}.csv", index=False)

    fig, axes = plt.subplots(len(samples), len(attn_models), figsize=(3.4 * len(attn_models), 3.3 * len(samples)))
    for r_idx, (label, row) in enumerate(samples):
        # Plot only the first slide for clean 2D tissue layout.
        first_slide = Path(str(row["local_paths"]).split("|")[0])
        feats, coords = load_patient_bag([first_slide])
        f_t = torch.from_numpy(feats).to(device, dtype=torch.float32)
        c_t = torch.from_numpy(coords).to(device, dtype=torch.float32)

        for c_idx, m in enumerate(attn_models):
            ax = axes[r_idx, c_idx]
            ckpt_p = c_dir / m / "fold_0" / "best_model.pt"
            if not ckpt_p.exists():
                ax.axis("off")
                continue
            ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
            model = build_deep_model(m, in_dim=int(ckpt["in_dim"]), n_bins=4).to(device)
            model.load_state_dict(ckpt["model_state"])
            model.eval()
            _, w = model(f_t, coords=c_t)
            w_np = w.detach().cpu().numpy()
            ent = _normalized_entropy(w_np)
            ranks = pd.Series(w_np).rank(pct=True).to_numpy()

            ax.scatter(coords[:, 0], coords[:, 1], c=ranks, cmap="inferno", s=4, linewidths=0)
            ax.invert_yaxis()
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(f"{m} (H={ent:.2f})", fontweight="bold")
            else:
                ax.set_title(f"H={ent:.2f}", fontsize=8.5)
            if c_idx == 0:
                ax.set_ylabel(f"{label}\n{row['patient_id']}", fontweight="bold")

    fig.suptitle(f"2D Spatial Patch Attention Maps ({cohort}, Percentile-Scaled Weights)", fontweight="bold")
    fig.tight_layout()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"fig7_spatial_attention_{cohort.lower()}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"fig7_spatial_attention_{cohort.lower()}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved Figure 7 & attention entropy CSV to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Spatial attention maps & coordinate-shuffle ablation.")
    parser.add_argument("--patient-dir", type=Path, required=True)
    parser.add_argument("--cohorts", nargs="+", default=["TCGA-LUAD", "TCGA-PAAD"])
    parser.add_argument("--focus-cohort", default="TCGA-LUAD")
    parser.add_argument("--endpoint", default="OS")
    parser.add_argument("--n-repeats", type=int, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("paper_artifacts/figures"))
    args = parser.parse_args()

    device = select_device("auto")
    run_coord_shuffle_ablation(args.patient_dir, args.cohorts, args.endpoint, args.n_repeats, args.out_dir.parent / "tables", device)
    plot_fig7_spatial_attention(args.patient_dir, args.focus_cohort, args.endpoint, args.out_dir, device)


if __name__ == "__main__":
    main()
