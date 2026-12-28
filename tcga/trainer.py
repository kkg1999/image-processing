"""3-way rotating TCGA CV trainer (64/16/20) + zero-shot CPTAC external evaluation."""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from .config import ExperimentConfig, atomic_write_text, select_device, set_seed
from .data import (
    WSISurvivalBagDataset,
    compute_mean_pooled_matrix,
    compute_rff_kme_matrix,
    infer_feature_dim,
    split_dev_train_val,
)
from .losses import NLLSurvLoss, assign_time_bins, fit_time_bins, hazards_to_risk
from .metrics import (
    breslow_survival_at_times,
    concordance_index,
    interpolate_survival_grid,
    ipcw_integrated_brier_score,
    uno_c_index,
)
from .models import (
    MODEL_LAYERS,
    HistoKernelRidgeCox,
    MeanPoolRidgeCox,
    build_deep_model,
    count_parameters,
    sample_multiscale_rff,
)

LOGGER = logging.getLogger(__name__)


def _sync_device(device: torch.device) -> None:
    """Synchronize accelerator before reading wall-clock timers."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def _standardize_with_train_stats(risks: np.ndarray, mean: float, std: float) -> np.ndarray:
    """Standardize risk scores using training-fold mean/std only (zero test leakage)."""
    return (risks - mean) / (std if std > 1e-8 else 1.0)


def _finite_eval_times(times: np.ndarray, events: np.ndarray, bin_edges: np.ndarray) -> np.ndarray:
    """Return ``n_bins`` finite upper time cutpoints for saving survival curves S(t_k)."""
    ev_times = np.asarray(times, dtype=np.float64)[np.asarray(events) == 1]
    inner = np.asarray(bin_edges[1:-1], dtype=np.float64)
    q95 = float(np.quantile(ev_times, 0.95)) if ev_times.size > 0 else float(np.max(times))
    t_last = max(q95, float(inner[-1]) + 1.0) if inner.size > 0 else max(q95, 1.0)
    return np.append(inner, t_last)


def _attach_survival_columns(
    df: pd.DataFrame,
    surv_mat: np.ndarray,
    eval_times: np.ndarray,
) -> pd.DataFrame:
    """Attach ``surv_0..K-1`` and ``bin_t_0..K-1`` columns to a prediction dataframe."""
    for k in range(surv_mat.shape[1]):
        df[f"surv_{k}"] = surv_mat[:, k]
        df[f"bin_t_{k}"] = float(eval_times[k])
    return df


def _run_mean_cox_fold(
    X_all: np.ndarray,
    manifest: pd.DataFrame,
    fold: int,
    fold_dir: Path,
    cfg: ExperimentConfig,
) -> Tuple[pd.DataFrame, float, Dict[str, float]]:
    """Train Model 1A (Mean-Pool Ridge Cox) on 64/16/20 with Breslow survival export."""
    t0 = time.perf_counter()
    dev_df = manifest[manifest["fold"] != fold].copy()
    test_mask = manifest["fold"].to_numpy() == fold

    dev_df = dev_df.assign(_orig_idx=np.flatnonzero(~test_mask))
    tr_df, val_df = split_dev_train_val(
        dev_df, cfg.inner_val_splits, cfg.split_mode, seed=cfg.seed + fold
    )
    tr_idx = tr_df["_orig_idx"].to_numpy()
    val_idx = val_df["_orig_idx"].to_numpy()
    dev_idx = dev_df["_orig_idx"].to_numpy()
    test_idx = np.flatnonzero(test_mask)

    inner_scaler = StandardScaler()
    X_tr = inner_scaler.fit_transform(X_all[tr_idx])
    X_val = inner_scaler.transform(X_all[val_idx])
    t_tr, e_tr = manifest.loc[tr_idx, "time"].to_numpy(), manifest.loc[tr_idx, "event"].to_numpy()
    t_val, e_val = manifest.loc[val_idx, "time"].to_numpy(), manifest.loc[val_idx, "event"].to_numpy()

    best_l2 = cfg.cox_l2_grid[0]
    best_val_c = -1.0
    if e_tr.sum() >= 1 and e_val.sum() >= 1:
        for l2 in cfg.cox_l2_grid:
            model = MeanPoolRidgeCox(l2_penalty=l2).fit(X_tr, t_tr, e_tr)
            c_val = concordance_index(t_val, model.predict_risk(X_val), e_val)
            if not math.isnan(c_val) and c_val > best_val_c:
                best_val_c = c_val
                best_l2 = l2

    scaler = StandardScaler()
    X_dev = scaler.fit_transform(X_all[dev_idx])
    X_test = scaler.transform(X_all[test_idx])
    t_dev, e_dev = manifest.loc[dev_idx, "time"].to_numpy(), manifest.loc[dev_idx, "event"].to_numpy()
    t_test, e_test = manifest.loc[test_idx, "time"].to_numpy(), manifest.loc[test_idx, "event"].to_numpy()

    final_model = MeanPoolRidgeCox(l2_penalty=best_l2).fit(X_dev, t_dev, e_dev)
    dev_risks = final_model.predict_risk(X_dev)
    train_mean, train_std = float(np.mean(dev_risks)), float(np.std(dev_risks))
    train_median = float(np.median(dev_risks))
    train_time_sec = time.perf_counter() - t0

    bin_edges = fit_time_bins(t_dev, e_dev, n_bins=cfg.n_bins)
    eval_times = _finite_eval_times(t_dev, e_dev, bin_edges)

    t_inf = time.perf_counter()
    test_risks = final_model.predict_risk(X_test)
    test_surv = breslow_survival_at_times(t_dev, e_dev, dev_risks, test_risks, eval_times)
    infer_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(1, len(test_idx))
    test_c = concordance_index(t_test, test_risks, e_test)

    fold_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        fold_dir / "mean_cox_model.npz",
        coef=final_model.coef_,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
        train_risk_mean=np.array(train_mean, dtype=np.float64),
        train_risk_std=np.array(train_std, dtype=np.float64),
        train_risk_median=np.array(train_median, dtype=np.float64),
        train_times=t_dev,
        train_events=e_dev,
        train_risks=dev_risks,
        eval_times=eval_times,
        best_l2=np.array(best_l2, dtype=np.float64),
    )

    pred_df = manifest.loc[test_idx, ["patient_id", "tss", "time", "event", "fold"]].copy()
    pred_df["risk"] = test_risks
    pred_df["risk_z"] = _standardize_with_train_stats(test_risks, train_mean, train_std)
    pred_df["risk_high"] = (test_risks >= train_median).astype(int)
    pred_df = _attach_survival_columns(pred_df, test_surv, eval_times)

    telemetry = {
        "train_time_sec": float(train_time_sec),
        "infer_ms_per_slide": float(infer_ms),
        "best_epoch": 1.0,
        "stopped_epoch": 1.0,
    }
    return pred_df, float(test_c), telemetry


def _run_histokernel_fold(
    X_kme: np.ndarray,
    rff_w: np.ndarray,
    rff_b: np.ndarray,
    manifest: pd.DataFrame,
    fold: int,
    fold_dir: Path,
    cfg: ExperimentConfig,
) -> Tuple[pd.DataFrame, float, Dict[str, float]]:
    """Train Model 2E (HistoKernel RBF-MMD Ridge Cox) on 64/16/20 with Breslow survival."""
    t0 = time.perf_counter()
    dev_df = manifest[manifest["fold"] != fold].copy()
    test_mask = manifest["fold"].to_numpy() == fold

    dev_df = dev_df.assign(_orig_idx=np.flatnonzero(~test_mask))
    tr_df, val_df = split_dev_train_val(
        dev_df, cfg.inner_val_splits, cfg.split_mode, seed=cfg.seed + fold
    )
    tr_idx = tr_df["_orig_idx"].to_numpy()
    val_idx = val_df["_orig_idx"].to_numpy()
    dev_idx = dev_df["_orig_idx"].to_numpy()
    test_idx = np.flatnonzero(test_mask)

    KME_tr, KME_val = X_kme[tr_idx], X_kme[val_idx]
    t_tr, e_tr = manifest.loc[tr_idx, "time"].to_numpy(), manifest.loc[tr_idx, "event"].to_numpy()
    t_val, e_val = manifest.loc[val_idx, "time"].to_numpy(), manifest.loc[val_idx, "event"].to_numpy()

    sq_mmd_tr = HistoKernelRidgeCox.squared_mmd(KME_tr, KME_tr)
    off_diag = sq_mmd_tr[np.triu_indices(sq_mmd_tr.shape[0], k=1)]
    pos_dists = off_diag[off_diag > 0.0]
    median_sq_mmd = float(np.median(pos_dists)) if pos_dists.size > 0 else 1.0
    sigma_grid = [float(m) / max(median_sq_mmd, 1e-6) for m in cfg.histokernel_sigma_mults]

    best_sigma = sigma_grid[0]
    best_l2 = cfg.cox_l2_grid[0]
    best_val_c = -1.0
    if e_tr.sum() >= 1 and e_val.sum() >= 1:
        for sigma in sigma_grid:
            for l2 in cfg.cox_l2_grid:
                model = HistoKernelRidgeCox(sigma=sigma, l2_penalty=l2).fit(KME_tr, t_tr, e_tr)
                c_val = concordance_index(t_val, model.predict_risk(KME_val), e_val)
                if not math.isnan(c_val) and c_val > best_val_c:
                    best_val_c = c_val
                    best_sigma = sigma
                    best_l2 = l2

    KME_dev, KME_test = X_kme[dev_idx], X_kme[test_idx]
    t_dev, e_dev = manifest.loc[dev_idx, "time"].to_numpy(), manifest.loc[dev_idx, "event"].to_numpy()
    t_test, e_test = manifest.loc[test_idx, "time"].to_numpy(), manifest.loc[test_idx, "event"].to_numpy()

    final_model = HistoKernelRidgeCox(sigma=best_sigma, l2_penalty=best_l2).fit(KME_dev, t_dev, e_dev)
    dev_risks = final_model.predict_risk(KME_dev)
    train_mean, train_std = float(np.mean(dev_risks)), float(np.std(dev_risks))
    train_median = float(np.median(dev_risks))
    train_time_sec = time.perf_counter() - t0

    bin_edges = fit_time_bins(t_dev, e_dev, n_bins=cfg.n_bins)
    eval_times = _finite_eval_times(t_dev, e_dev, bin_edges)

    t_inf = time.perf_counter()
    test_risks = final_model.predict_risk(KME_test)
    test_surv = breslow_survival_at_times(t_dev, e_dev, dev_risks, test_risks, eval_times)
    infer_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(1, len(test_idx))
    test_c = concordance_index(t_test, test_risks, e_test)

    fold_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        fold_dir / "histokernel_model.npz",
        support_kme=final_model.support_kme_,
        alpha=final_model.alpha_,
        sigma=np.array(best_sigma, dtype=np.float64),
        best_l2=np.array(best_l2, dtype=np.float64),
        rff_w=rff_w,
        rff_b=rff_b,
        train_risk_mean=np.array(train_mean, dtype=np.float64),
        train_risk_std=np.array(train_std, dtype=np.float64),
        train_risk_median=np.array(train_median, dtype=np.float64),
        train_times=t_dev,
        train_events=e_dev,
        train_risks=dev_risks,
        eval_times=eval_times,
    )

    pred_df = manifest.loc[test_idx, ["patient_id", "tss", "time", "event", "fold"]].copy()
    pred_df["risk"] = test_risks
    pred_df["risk_z"] = _standardize_with_train_stats(test_risks, train_mean, train_std)
    pred_df["risk_high"] = (test_risks >= train_median).astype(int)
    pred_df = _attach_survival_columns(pred_df, test_surv, eval_times)

    telemetry = {
        "train_time_sec": float(train_time_sec),
        "infer_ms_per_slide": float(infer_ms),
        "best_epoch": 1.0,
        "stopped_epoch": 1.0,
    }
    return pred_df, float(test_c), telemetry


@torch.no_grad()
def _predict_deep_mil(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: NLLSurvLoss | None = None,
) -> Tuple[float, float, np.ndarray, np.ndarray, float]:
    """Run deterministic inference on full unsubsampled bags, returning risks & survival curves."""
    model.eval()
    losses: List[float] = []
    risks: List[float] = []
    survs: List[np.ndarray] = []
    times: List[float] = []
    events: List[int] = []

    _sync_device(device)
    t_start = time.perf_counter()

    for batch in loader:
        feats = batch["features"].squeeze(0).to(device, dtype=torch.float32)
        coords = batch["coords"].squeeze(0).to(device, dtype=torch.float32)
        logits, _ = model(feats, coords=coords)
        risk, survival = hazards_to_risk(logits)

        if criterion is not None:
            bin_label = batch["bin_label"].to(device)
            event_t = batch["event"].to(device)
            losses.append(float(criterion(logits, bin_label, event_t).item()))

        risks.append(float(risk.item()))
        survs.append(survival.squeeze(0).detach().cpu().numpy().astype(np.float64))
        times.append(float(batch["time"].item()))
        events.append(int(batch["event"].item()))

    _sync_device(device)
    infer_ms = ((time.perf_counter() - t_start) * 1000.0) / max(1, len(risks))

    risk_arr = np.asarray(risks, dtype=np.float64)
    surv_mat = np.stack(survs, axis=0) if survs else np.zeros((0, 4), dtype=np.float64)
    c_idx = concordance_index(np.asarray(times), risk_arr, np.asarray(events))
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    return mean_loss, float(c_idx), risk_arr, surv_mat, float(infer_ms)


def _run_deep_mil_fold(
    model_name: str,
    manifest: pd.DataFrame,
    fold: int,
    in_dim: int,
    fold_dir: Path,
    cfg: ExperimentConfig,
    device: torch.device,
) -> Tuple[pd.DataFrame, float, Dict[str, float]]:
    """Train deep MIL models on 64% Train, early-stop on 16% Inner-Val, score 20% Test."""
    set_seed(cfg.seed + fold)

    dev_df = manifest[manifest["fold"] != fold].reset_index(drop=True)
    test_df = manifest[manifest["fold"] == fold].reset_index(drop=True)
    train_df, val_df = split_dev_train_val(
        dev_df, cfg.inner_val_splits, cfg.split_mode, seed=cfg.seed + fold
    )

    bin_edges = fit_time_bins(
        train_df["time"].to_numpy(), train_df["event"].to_numpy(), n_bins=cfg.n_bins
    )
    eval_times = _finite_eval_times(
        train_df["time"].to_numpy(), train_df["event"].to_numpy(), bin_edges
    )
    train_bins = assign_time_bins(train_df["time"].to_numpy(), bin_edges)
    val_bins = assign_time_bins(val_df["time"].to_numpy(), bin_edges)
    test_bins = assign_time_bins(test_df["time"].to_numpy(), bin_edges)

    train_loader = DataLoader(
        WSISurvivalBagDataset(train_df, train_bins, max_patches=cfg.max_patches_train, seed=cfg.seed + fold),
        batch_size=1,
        shuffle=True,
        num_workers=0,
    )
    train_eval_loader = DataLoader(
        WSISurvivalBagDataset(train_df, train_bins, max_patches=None, seed=cfg.seed + fold),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    val_loader = DataLoader(
        WSISurvivalBagDataset(val_df, val_bins, max_patches=None, seed=cfg.seed + fold),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )
    test_loader = DataLoader(
        WSISurvivalBagDataset(test_df, test_bins, max_patches=None, seed=cfg.seed + fold),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model = build_deep_model(
        model_name=model_name,
        in_dim=in_dim,
        n_bins=cfg.n_bins,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    ).to(device)
    criterion = NLLSurvLoss(alpha=cfg.nll_alpha)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_val_loss = float("inf")
    best_epoch = 1
    stopped_epoch = cfg.epochs
    epochs_no_improve = 0
    ckpt_path = fold_dir / "best_model.pt"
    accum = max(1, min(cfg.grad_accum_steps, len(train_df)))

    _sync_device(device)
    train_t0 = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            feats = batch["features"].squeeze(0).to(device, dtype=torch.float32)
            coords = batch["coords"].squeeze(0).to(device, dtype=torch.float32)
            bin_label = batch["bin_label"].to(device)
            event = batch["event"].to(device)

            logits, _ = model(feats, coords=coords)
            loss = criterion(logits, bin_label, event)

            if cfg.sral_aux_weight > 0.0 and hasattr(model, "compute_aux_loss"):
                loss = loss + cfg.sral_aux_weight * model.compute_aux_loss(feats)
            if cfg.acmil_aux_weight > 0.0 and hasattr(model, "pop_branch_aux_loss"):
                loss = loss + cfg.acmil_aux_weight * model.pop_branch_aux_loss(criterion, bin_label, event)

            (loss / accum).backward()
            running_loss += float(loss.item())

            if step % accum == 0 or step == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        scheduler.step()
        val_loss, val_c, _, _, _ = _predict_deep_mil(model, val_loader, device, criterion=criterion)
        LOGGER.info(
            "  [fold %d | ep %02d/%02d] train_nll=%.4f | inner_val_nll=%.4f | inner_val_c=%.4f",
            fold,
            epoch,
            cfg.epochs,
            running_loss / max(1, len(train_loader)),
            val_loss,
            val_c,
        )

        if not math.isnan(val_loss) and val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "bin_edges": bin_edges,
                    "eval_times": eval_times,
                    "in_dim": in_dim,
                    "best_epoch": best_epoch,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= cfg.patience:
                stopped_epoch = epoch
                LOGGER.info("  [fold %d] Early stopping triggered at epoch %d.", fold, epoch)
                break

    _sync_device(device)
    train_time_sec = time.perf_counter() - train_t0

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])

    _, _, train_risks, _, _ = _predict_deep_mil(model, train_eval_loader, device, criterion=None)
    train_mean, train_std = float(np.mean(train_risks)), float(np.std(train_risks))
    train_median = float(np.median(train_risks))
    ckpt["train_risk_mean"] = train_mean
    ckpt["train_risk_std"] = train_std
    ckpt["train_risk_median"] = train_median
    ckpt["train_times"] = train_df["time"].to_numpy(dtype=np.float64)
    ckpt["train_events"] = train_df["event"].to_numpy(dtype=np.int64)
    torch.save(ckpt, ckpt_path)

    _, test_c, test_risks, test_surv, infer_ms = _predict_deep_mil(
        model, test_loader, device, criterion=None
    )
    LOGGER.info(
        "  [fold %d] Untouched Internal Test C-index = %.4f (best_ep=%d, %.1fs train, %.1f ms/slide)",
        fold,
        test_c,
        best_epoch,
        train_time_sec,
        infer_ms,
    )

    pred_df = test_df[["patient_id", "tss", "time", "event", "fold"]].copy()
    pred_df["risk"] = test_risks
    pred_df["risk_z"] = _standardize_with_train_stats(test_risks, train_mean, train_std)
    pred_df["risk_high"] = (test_risks >= train_median).astype(int)
    pred_df = _attach_survival_columns(pred_df, test_surv, eval_times)

    telemetry = {
        "train_time_sec": float(train_time_sec),
        "infer_ms_per_slide": float(infer_ms),
        "best_epoch": float(best_epoch),
        "stopped_epoch": float(stopped_epoch),
    }
    return pred_df, float(test_c), telemetry


def _compute_oof_calibration_metrics(oof_df: pd.DataFrame, n_bins: int) -> Tuple[float, float]:
    """Compute OOF Uno's C-index and IPCW IBS from saved per-fold survival curves."""
    times = oof_df["time"].to_numpy(dtype=np.float64)
    events = oof_df["event"].to_numpy(dtype=np.int64)
    risks = oof_df["risk_z"].to_numpy(dtype=np.float64)
    oof_uno = uno_c_index(times, events, times, events, risks)

    surv_cols = [f"surv_{k}" for k in range(n_bins)]
    time_cols = [f"bin_t_{k}" for k in range(n_bins)]
    if not all(c in oof_df.columns for c in surv_cols + time_cols):
        return float(oof_uno), float("nan")

    ev_times = times[events == 1]
    if ev_times.size < 4:
        return float(oof_uno), float("nan")

    t_min = float(np.quantile(ev_times, 0.10))
    t_max = float(np.quantile(ev_times, 0.85))
    if t_max <= t_min:
        return float(oof_uno), float("nan")

    grid = np.linspace(t_min, t_max, 25)
    interp = interpolate_survival_grid(
        oof_df[time_cols].to_numpy(dtype=np.float64),
        oof_df[surv_cols].to_numpy(dtype=np.float64),
        grid,
    )
    ibs = ipcw_integrated_brier_score(times, events, times, events, interp, grid)
    return float(oof_uno), float(ibs)


def run_cohort_model(
    cohort: str,
    endpoint: str,
    model_name: str,
    manifest: pd.DataFrame,
    cfg: ExperimentConfig,
) -> Dict[str, object]:
    """Run rotating 3-way 5-fold CV for one (TCGA cohort, model) pair with resume support."""
    run_dir = cfg.output_dir / cohort / f"{endpoint}_{cfg.split_mode}" / model_name
    metrics_path = run_dir / "metrics.json"
    if cfg.resume and metrics_path.exists():
        LOGGER.info("[%s | %s] Loading cached internal CV result from %s", cohort, model_name, metrics_path)
        cached = json.loads(metrics_path.read_text(encoding="utf-8"))
        cached.setdefault("layer", MODEL_LAYERS.get(model_name, ""))
        return cached

    run_dir.mkdir(parents=True, exist_ok=True)
    device = select_device(cfg.device)
    in_dim = infer_feature_dim(manifest)

    X_mean = compute_mean_pooled_matrix(manifest) if model_name == "mean_cox" else None
    X_kme = None
    rff_w = None
    rff_b = None
    if model_name == "histokernel":
        rff_w, rff_b = sample_multiscale_rff(
            in_dim=in_dim, rff_dim=cfg.histokernel_rff_dim, seed=cfg.seed
        )
        X_kme = compute_rff_kme_matrix(manifest, rff_w, rff_b)

    fold_c_indices: List[float] = []
    fold_train_secs: List[float] = []
    fold_infer_ms: List[float] = []
    fold_best_epochs: List[float] = []
    fold_stopped_epochs: List[float] = []
    oof_frames: List[pd.DataFrame] = []

    for fold in range(cfg.n_folds):
        fold_dir = run_dir / f"fold_{fold}"
        fold_pred_path = fold_dir / "test_predictions.csv"
        fold_tel_path = fold_dir / "telemetry.json"

        if cfg.resume and fold_pred_path.exists():
            pred_df = pd.read_csv(fold_pred_path)
            fold_c = concordance_index(
                pred_df["time"].to_numpy(), pred_df["risk"].to_numpy(), pred_df["event"].to_numpy()
            )
            tel = json.loads(fold_tel_path.read_text(encoding="utf-8")) if fold_tel_path.exists() else {}
            LOGGER.info("[%s | %s | fold %d] Resumed cached test C-index=%.4f", cohort, model_name, fold, fold_c)
        else:
            LOGGER.info("[%s | %s | fold %d] Training on %s...", cohort, model_name, fold, device)
            if model_name == "mean_cox":
                assert X_mean is not None
                pred_df, fold_c, tel = _run_mean_cox_fold(X_mean, manifest, fold, fold_dir, cfg)
            elif model_name == "histokernel":
                assert X_kme is not None and rff_w is not None and rff_b is not None
                pred_df, fold_c, tel = _run_histokernel_fold(
                    X_kme, rff_w, rff_b, manifest, fold, fold_dir, cfg
                )
            else:
                pred_df, fold_c, tel = _run_deep_mil_fold(
                    model_name, manifest, fold, in_dim, fold_dir, cfg, device
                )
            fold_dir.mkdir(parents=True, exist_ok=True)
            pred_df.to_csv(fold_pred_path, index=False)
            atomic_write_text(fold_tel_path, json.dumps(tel, indent=2))

        fold_c_indices.append(float(fold_c))
        fold_train_secs.append(float(tel.get("train_time_sec", float("nan"))))
        fold_infer_ms.append(float(tel.get("infer_ms_per_slide", float("nan"))))
        fold_best_epochs.append(float(tel.get("best_epoch", float("nan"))))
        fold_stopped_epochs.append(float(tel.get("stopped_epoch", float("nan"))))
        oof_frames.append(pred_df)

    oof_df = pd.concat(oof_frames, axis=0, ignore_index=True)
    oof_df.to_csv(run_dir / "oof_predictions.csv", index=False)

    oof_c = concordance_index(
        oof_df["time"].to_numpy(), oof_df["risk_z"].to_numpy(), oof_df["event"].to_numpy()
    )
    oof_uno_c, oof_ibs = _compute_oof_calibration_metrics(oof_df, n_bins=cfg.n_bins)

    if model_name == "mean_cox":
        n_params = int(in_dim)
    elif model_name == "histokernel":
        n_params = int(round(len(manifest) * (cfg.n_folds - 1) / cfg.n_folds))
    else:
        n_params = count_parameters(
            build_deep_model(
                model_name, in_dim=in_dim, n_bins=cfg.n_bins, hidden_dim=cfg.hidden_dim, dropout=cfg.dropout
            )
        )

    summary = {
        "cohort": cohort,
        "endpoint": endpoint,
        "split_mode": cfg.split_mode,
        "layer": MODEL_LAYERS.get(model_name, ""),
        "model": model_name,
        "n_patients": int(len(manifest)),
        "n_events": int(manifest["event"].sum()),
        "mean_c_index": float(np.nanmean(fold_c_indices)),
        "std_c_index": float(np.nanstd(fold_c_indices)),
        "oof_c_index": float(oof_c),
        "oof_uno_c": float(oof_uno_c),
        "oof_ibs": float(oof_ibs),
        "fold_c_indices": fold_c_indices,
        "n_params": n_params,
        "train_time_sec": float(np.nansum(fold_train_secs)),
        "infer_ms_per_slide": float(np.nanmean(fold_infer_ms)),
        "mean_best_epoch": float(np.nanmean(fold_best_epochs)),
        "mean_stopped_epoch": float(np.nanmean(fold_stopped_epochs)),
    }
    atomic_write_text(metrics_path, json.dumps(summary, indent=2))
    LOGGER.info(
        "[%s | %s (%s)] Internal -> C=%.4f ± %.4f | OOF=%.4f | Uno=%.4f | IBS=%.4f | %.1fs",
        cohort,
        model_name,
        summary["layer"],
        summary["mean_c_index"],
        summary["std_c_index"],
        summary["oof_c_index"],
        summary["oof_uno_c"],
        summary["oof_ibs"],
        summary["train_time_sec"],
    )
    return summary


def evaluate_external_cptac(
    tcga_cohort: str,
    cptac_cohort: str,
    endpoint: str,
    model_name: str,
    cptac_manifest: pd.DataFrame,
    cfg: ExperimentConfig,
) -> Dict[str, object]:
    """Zero-shot evaluate all K locked TCGA fold models on an untouched CPTAC cohort."""
    run_dir = cfg.output_dir / tcga_cohort / f"{endpoint}_{cfg.split_mode}" / model_name
    ext_metrics_path = run_dir / f"external_{cptac_cohort}_metrics.json"
    if cfg.resume and ext_metrics_path.exists():
        LOGGER.info(
            "[%s -> %s | %s] Loading cached external result from %s",
            tcga_cohort,
            cptac_cohort,
            model_name,
            ext_metrics_path,
        )
        return json.loads(ext_metrics_path.read_text(encoding="utf-8"))

    device = select_device(cfg.device)
    times = cptac_manifest["time"].to_numpy(dtype=np.float64)
    events = cptac_manifest["event"].to_numpy(dtype=np.int64)

    X_ext_mean = compute_mean_pooled_matrix(cptac_manifest) if model_name == "mean_cox" else None
    X_ext_kme = None
    if model_name == "histokernel":
        fold0_state = np.load(run_dir / "fold_0" / "histokernel_model.npz")
        X_ext_kme = compute_rff_kme_matrix(cptac_manifest, fold0_state["rff_w"], fold0_state["rff_b"])

    ext_loader = (
        DataLoader(WSISurvivalBagDataset(cptac_manifest, max_patches=None), batch_size=1, shuffle=False, num_workers=0)
        if model_name not in {"mean_cox", "histokernel"}
        else None
    )

    fold_c_indices: List[float] = []
    fold_risk_z_matrix: List[np.ndarray] = []
    fold_z_medians: List[float] = []
    fold_survs: List[np.ndarray] = []
    fold_eval_times: List[np.ndarray] = []
    fold_infer_ms: List[float] = []
    pred_table = cptac_manifest[["patient_id", "time", "event", "n_slides"]].copy()

    for fold in range(cfg.n_folds):
        fold_dir = run_dir / f"fold_{fold}"
        if model_name == "mean_cox":
            assert X_ext_mean is not None
            state = np.load(fold_dir / "mean_cox_model.npz")
            t_inf = time.perf_counter()
            X_scaled = (X_ext_mean - state["scaler_mean"]) / np.where(
                state["scaler_scale"] == 0.0, 1.0, state["scaler_scale"]
            )
            raw_risks = X_scaled @ state["coef"]
            eval_times = state["eval_times"]
            surv_mat = breslow_survival_at_times(
                state["train_times"], state["train_events"], state["train_risks"], raw_risks, eval_times
            )
            infer_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(1, len(times))
            train_mean = float(state["train_risk_mean"])
            train_std = float(state["train_risk_std"])
            train_median = float(state["train_risk_median"]) if "train_risk_median" in state else train_mean
        elif model_name == "histokernel":
            assert X_ext_kme is not None
            state = np.load(fold_dir / "histokernel_model.npz")
            t_inf = time.perf_counter()
            sq_mmd = HistoKernelRidgeCox.squared_mmd(X_ext_kme, state["support_kme"])
            K_ext = np.exp(-float(state["sigma"]) * sq_mmd)
            raw_risks = K_ext @ state["alpha"]
            eval_times = state["eval_times"]
            surv_mat = breslow_survival_at_times(
                state["train_times"], state["train_events"], state["train_risks"], raw_risks, eval_times
            )
            infer_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(1, len(times))
            train_mean = float(state["train_risk_mean"])
            train_std = float(state["train_risk_std"])
            train_median = float(state["train_risk_median"]) if "train_risk_median" in state else train_mean
        else:
            assert ext_loader is not None
            ckpt = torch.load(fold_dir / "best_model.pt", map_location=device, weights_only=False)
            model = build_deep_model(
                model_name=model_name,
                in_dim=int(ckpt["in_dim"]),
                n_bins=cfg.n_bins,
                hidden_dim=cfg.hidden_dim,
                dropout=cfg.dropout,
            ).to(device)
            model.load_state_dict(ckpt["model_state"])
            _, _, raw_risks, surv_mat, infer_ms = _predict_deep_mil(
                model, ext_loader, device, criterion=None
            )
            eval_times = np.asarray(ckpt["eval_times"], dtype=np.float64)
            train_mean = float(ckpt["train_risk_mean"])
            train_std = float(ckpt["train_risk_std"])
            train_median = float(ckpt.get("train_risk_median", train_mean))

        fold_c = concordance_index(times, raw_risks, events)
        risk_z = _standardize_with_train_stats(raw_risks, train_mean, train_std)
        z_med = float((train_median - train_mean) / (train_std if train_std > 1e-8 else 1.0))

        fold_c_indices.append(float(fold_c))
        fold_risk_z_matrix.append(risk_z)
        fold_z_medians.append(z_med)
        fold_survs.append(surv_mat)
        fold_eval_times.append(eval_times)
        fold_infer_ms.append(float(infer_ms))
        pred_table[f"risk_fold_{fold}"] = raw_risks
        pred_table[f"risk_z_fold_{fold}"] = risk_z

    ensemble_risk = np.mean(np.stack(fold_risk_z_matrix, axis=0), axis=0)
    ensemble_threshold = float(np.mean(fold_z_medians))
    ensemble_c = concordance_index(times, ensemble_risk, events)
    ensemble_uno_c = uno_c_index(times, events, times, events, ensemble_risk)

    # Align and average fold survival curves on median TCGA training cutpoints (zero CPTAC leakage).
    common_times = np.median(np.stack(fold_eval_times, axis=0), axis=0)
    aligned_survs = [
        interpolate_survival_grid(np.broadcast_to(et, s.shape), s, common_times)
        for s, et in zip(fold_survs, fold_eval_times)
    ]
    ensemble_surv = np.mean(np.stack(aligned_survs, axis=0), axis=0)

    ev_times = times[events == 1]
    ext_ibs = float("nan")
    if ev_times.size >= 4:
        t_min = float(np.quantile(ev_times, 0.10))
        t_max = float(np.quantile(ev_times, 0.85))
        if t_max > t_min:
            grid = np.linspace(t_min, t_max, 25)
            interp_ext = interpolate_survival_grid(
                np.broadcast_to(common_times, ensemble_surv.shape), ensemble_surv, grid
            )
            ext_ibs = ipcw_integrated_brier_score(times, events, times, events, interp_ext, grid)

    pred_table["ensemble_risk_z"] = ensemble_risk
    pred_table["risk_high"] = (ensemble_risk >= ensemble_threshold).astype(int)
    pred_table["train_risk_z_threshold"] = ensemble_threshold
    pred_table = _attach_survival_columns(pred_table, ensemble_surv, common_times)
    pred_table.to_csv(run_dir / f"external_{cptac_cohort}_predictions.csv", index=False)

    ext_summary = {
        "ext_cohort": cptac_cohort,
        "ext_n_patients": int(len(cptac_manifest)),
        "ext_n_events": int(cptac_manifest["event"].sum()),
        "ext_mean_c_index": float(np.nanmean(fold_c_indices)),
        "ext_std_c_index": float(np.nanstd(fold_c_indices)),
        "ext_ensemble_c_index": float(ensemble_c),
        "ext_uno_c": float(ensemble_uno_c),
        "ext_ibs": float(ext_ibs),
        "ext_infer_ms_per_slide": float(np.nanmean(fold_infer_ms)),
        "ext_fold_c_indices": fold_c_indices,
    }
    atomic_write_text(ext_metrics_path, json.dumps(ext_summary, indent=2))
    LOGGER.info(
        "[%s -> %s | %s] External -> Mean C=%.4f ± %.4f | Ens C=%.4f | Uno=%.4f | IBS=%.4f",
        tcga_cohort,
        cptac_cohort,
        model_name,
        ext_summary["ext_mean_c_index"],
        ext_summary["ext_std_c_index"],
        ext_summary["ext_ensemble_c_index"],
        ext_summary["ext_uno_c"],
        ext_summary["ext_ibs"],
    )
    return ext_summary
