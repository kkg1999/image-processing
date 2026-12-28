"""Pan-TCGA & CPTAC clinical loading, selective HF .h5 streaming, 3-way splits, and Dataset."""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch.utils.data import Dataset

from .config import (
    ExperimentConfig,
    GDC_CASES_URL,
    TCGA_CDR_URL,
    matching_cptac_cohort,
    normalize_cohort_name,
    resolve_endpoint,
    short_cohort_name,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ParsedTCGASlide:
    """Metadata parsed from a standard TCGA slide filename/barcode."""

    remote_path: str
    slide_id: str
    patient_id: str
    tss: str
    sample_type: str
    is_diagnostic: bool


def parse_tcga_slide_path(remote_path: str) -> Optional[ParsedTCGASlide]:
    """Parse TCGA barcode fields from an .h5 slide filename."""
    stem = Path(remote_path).stem
    barcode = stem.split(".")[0]
    parts = barcode.split("-")
    if len(parts) < 4 or parts[0].upper() != "TCGA":
        return None

    tss = parts[1].upper()
    patient_id = "-".join(parts[:3]).upper()
    sample_type = parts[3][:2]
    upper_barcode = barcode.upper()
    is_frozen = ("-TS" in upper_barcode) or ("-BS" in upper_barcode)
    is_diagnostic = ("-DX" in upper_barcode) or (not is_frozen)

    return ParsedTCGASlide(
        remote_path=remote_path,
        slide_id=stem,
        patient_id=patient_id,
        tss=tss,
        sample_type=sample_type,
        is_diagnostic=is_diagnostic,
    )


def download_tcga_cdr(data_dir: Path) -> Path:
    """Download and cache the pan-cancer TCGA-CDR clinical survival table atomically.

    Citation:
        Liu, J., et al. (2018). An Integrated TCGA Pan-Cancer Clinical Data Resource to
        Drive High-Quality Survival Outcome Analytics. Cell, 173(2), 400-416.e11.
        DOI: 10.1016/j.cell.2018.02.052
    """
    dest = data_dir / "TCGA_CDR_Survival_SupplementalTable_S1.tsv"
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tsv.tmp")
    LOGGER.info("Downloading TCGA-CDR clinical survival table to %s ...", dest)
    req = urllib.request.Request(
        TCGA_CDR_URL,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        shutil.copyfileobj(resp, out)
    os.replace(tmp, dest)
    return dest


def load_cohort_clinical(data_dir: Path, cohort: str, endpoint: str) -> pd.DataFrame:
    """Load patient-level clinical survival labels for one TCGA cohort."""
    cdr_path = download_tcga_cdr(data_dir)
    df = pd.read_csv(cdr_path, sep="\t", low_memory=False)
    abbr = short_cohort_name(cohort)

    time_col = f"{endpoint}.time"
    required = ["_PATIENT", "cancer type abbreviation", endpoint, time_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"TCGA-CDR table missing expected columns: {missing}")

    sub = df[df["cancer type abbreviation"].astype(str).str.upper() == abbr].copy()
    sub = sub.rename(columns={"_PATIENT": "patient_id", endpoint: "event", time_col: "time"})
    sub["patient_id"] = sub["patient_id"].astype(str).str.upper().str.strip()
    sub["event"] = pd.to_numeric(sub["event"], errors="coerce")
    sub["time"] = pd.to_numeric(sub["time"], errors="coerce")

    sub = sub.dropna(subset=["patient_id", "event", "time"])
    sub = sub[sub["time"] > 0.0]
    sub = sub.drop_duplicates(subset=["patient_id"], keep="first")
    sub["event"] = sub["event"].astype(int)
    sub["endpoint"] = endpoint
    return sub[["patient_id", "time", "event", "endpoint"]].reset_index(drop=True)


def fetch_cptac_clinical_gdc(data_dir: Path) -> Path:
    """Fetch open-access CPTAC-2 & CPTAC-3 OS clinical data from the NCI GDC Cases API.

    Uses Python's standard library (zero extra dependencies, no authentication token).

    Citations:
        - Edwards, N. J., et al. (2015). The CPTAC Data Portal: A Resource for Cancer
          Proteomics Research. J. Proteome Res., 14(6), 2707-2713. DOI: 10.1021/pr501254j
        - Grossman, R. L., et al. (2016). Toward a Shared Vision for Cancer Genomic Data.
          N. Engl. J. Med., 375(12), 1109-1112. DOI: 10.1056/NEJMp1607591
    """
    dest = data_dir / "CPTAC_GDC_clinical_OS.tsv"
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    filters = {
        "op": "in",
        "content": {"field": "project.program.name", "value": ["CPTAC"]},
    }
    fields = ",".join(
        [
            "submitter_id",
            "project.project_id",
            "demographic.vital_status",
            "demographic.days_to_death",
            "diagnoses.days_to_last_follow_up",
            "follow_ups.days_to_follow_up",
        ]
    )

    rows: List[Dict[str, object]] = []
    offset = 0
    page_size = 1000
    LOGGER.info("Fetching open-access CPTAC clinical OS metadata from NCI GDC API...")

    while True:
        params = urllib.parse.urlencode(
            {
                "filters": json.dumps(filters),
                "fields": fields,
                "format": "JSON",
                "from": offset,
                "size": page_size,
            }
        )
        req = urllib.request.Request(
            f"{GDC_CASES_URL}?{params}",
            headers={"User-Agent": "tcga-surv-bench/0.2"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))

        hits = payload.get("data", {}).get("hits", [])
        if not hits:
            break

        for hit in hits:
            case_id = str(hit.get("submitter_id") or "").strip().upper()
            if not case_id:
                continue

            demo = hit.get("demographic") or {}
            vital = str(demo.get("vital_status") or "").strip().lower()
            if vital not in {"dead", "alive"}:
                continue

            days_to_death = demo.get("days_to_death")
            follow_candidates: List[float] = []
            for diag in hit.get("diagnoses") or []:
                val = diag.get("days_to_last_follow_up")
                if val is not None:
                    follow_candidates.append(float(val))
            for fu in hit.get("follow_ups") or []:
                val = fu.get("days_to_follow_up")
                if val is not None:
                    follow_candidates.append(float(val))

            if vital == "dead" and days_to_death is not None and float(days_to_death) > 0.0:
                event, surv_time = 1, float(days_to_death)
            elif vital == "alive" and follow_candidates and max(follow_candidates) > 0.0:
                event, surv_time = 0, float(max(follow_candidates))
            else:
                continue

            rows.append(
                {
                    "patient_id": case_id,
                    "gdc_project": (hit.get("project") or {}).get("project_id", ""),
                    "time": surv_time,
                    "event": event,
                    "endpoint": "OS",
                }
            )

        pagination = payload.get("data", {}).get("pagination", {})
        total = int(pagination.get("total", 0))
        offset += len(hits)
        if offset >= total:
            break

    df = pd.DataFrame(rows).drop_duplicates(subset=["patient_id"], keep="first")
    if df.empty:
        raise RuntimeError("No valid CPTAC OS clinical records retrieved from GDC API.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tsv.tmp")
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, dest)
    LOGGER.info("Cached %d CPTAC clinical OS cases to %s", len(df), dest)
    return dest


def load_cptac_clinical(data_dir: Path, custom_csv: Optional[Path] = None) -> pd.DataFrame:
    """Load CPTAC OS survival labels from a custom CSV (Patho-Bench/PDC) or NCI GDC."""
    if custom_csv is not None:
        sep = "\t" if custom_csv.suffix.lower() == ".tsv" else ","
        df = pd.read_csv(custom_csv, sep=sep, low_memory=False)
        lower_map = {c.lower(): c for c in df.columns}

        id_col = next((lower_map[k] for k in ("patient_id", "case_id", "submitter_id", "slide_id") if k in lower_map), None)
        time_col = next((lower_map[k] for k in ("time", "os.time", "survival_months", "days", "os_days") if k in lower_map), None)
        event_col = next((lower_map[k] for k in ("event", "os", "vital_status", "censorship") if k in lower_map), None)
        if not (id_col and time_col and event_col):
            raise KeyError(
                f"Custom CPTAC CSV {custom_csv} must have patient/case ID, time, and event/censorship columns."
            )

        out = pd.DataFrame(
            {
                "patient_id": df[id_col].astype(str).str.upper().str.strip(),
                "time": pd.to_numeric(df[time_col], errors="coerce"),
                "raw_event": df[event_col],
            }
        )
        # Patho-Bench / PORPOISE sometimes encode censorship (1 = censored, 0 = event).
        if event_col.lower() == "censorship":
            out["event"] = 1 - pd.to_numeric(out["raw_event"], errors="coerce")
        else:
            out["event"] = pd.to_numeric(out["raw_event"], errors="coerce")
        out = out.dropna(subset=["patient_id", "time", "event"])
        out = out[out["time"] > 0.0].drop_duplicates(subset=["patient_id"], keep="first")
        out["event"] = out["event"].astype(int)
        out["endpoint"] = "OS"
        return out[["patient_id", "time", "event", "endpoint"]].reset_index(drop=True)

    gdc_path = fetch_cptac_clinical_gdc(data_dir)
    return pd.read_csv(gdc_path, sep="\t")


def match_cptac_patient_id(remote_path: str, known_ids: Set[str]) -> Optional[str]:
    """Map a CPTAC .h5 filename (e.g., C3L-00004-21.h5 or 01BR001-...) to its case ID."""
    stem = Path(remote_path).stem.upper()
    if stem in known_ids:
        return stem

    base = stem.split(".")[0]
    parts = base.split("-")
    # Longest boundary-delimited prefix match handles both CPTAC-3 (C3L-00004) and CPTAC-2 (01BR001).
    for k in range(len(parts), 0, -1):
        candidate = "-".join(parts[:k])
        if candidate in known_ids:
            return candidate
    return None


def list_remote_slides(hf_repo: str, prefix: str) -> List[str]:
    """List remote .h5 files under a Hugging Face dataset prefix without downloading them."""
    api = HfApi()
    all_files = api.list_repo_files(repo_id=hf_repo, repo_type="dataset")
    return sorted(f for f in all_files if f.startswith(prefix) and f.endswith(".h5"))


def _download_one_with_retry(
    repo_id: str,
    filename: str,
    local_dir: str,
    repo_type: str = "dataset",
    max_attempts: int = 3,
    skip_log_path: Optional[Path] = None,
) -> Optional[str]:
    """Download one HF file, retrying 5xx/Xet CAS errors before skipping."""
    err: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return hf_hub_download(
                repo_id=repo_id,
                repo_type=repo_type,
                filename=filename,
                local_dir=local_dir,
            )
        except HfHubHTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status is not None and status < 500:
                raise  # keep 401/403/404 failing loudly
            err = exc
        except RuntimeError as exc:
            if not any(code in str(exc) for code in ("500", "502", "503", "504")):
                raise
            err = exc

        if attempt < max_attempts:
            wait = 2 ** attempt
            LOGGER.warning(
                "5xx error on %s; retrying in %ds (%d/%d)...",
                filename,
                wait,
                attempt,
                max_attempts,
            )
            time.sleep(wait)

    LOGGER.warning("Skipping %s after %d failed 5xx attempts: %s", filename, max_attempts, err)
    if skip_log_path is not None:
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        clean_err = " ".join(str(err).split())
        with open(skip_log_path, "a", encoding="utf-8") as fh:
            fh.write(f"{ts}\t{filename}\t{clean_err}\n")
    return None


def _download_needed_h5(cfg: ExperimentConfig, remote_paths: List[str]) -> Dict[str, str]:
    """Idempotently cache only the required .h5 slide files from Hugging Face."""
    cache_dir = cfg.feature_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    skip_log_path = cache_dir / "skipped_h5.log"

    local_map: Dict[str, str] = {}
    for rp in remote_paths:
        expected_local = cache_dir / Path(rp)
        if expected_local.exists() and expected_local.stat().st_size > 0:
            local_map[rp] = str(expected_local)
        else:
            downloaded = _download_one_with_retry(
                repo_id=cfg.hf_repo,
                filename=rp,
                repo_type="dataset",
                local_dir=str(cache_dir),
                skip_log_path=skip_log_path,
            )
            if downloaded is not None:
                local_map[rp] = str(Path(downloaded))
    return local_map


def _attach_local_paths_and_filter(
    manifest: pd.DataFrame,
    local_map: Dict[str, str],
    label: str,
) -> pd.DataFrame:
    """Keep only cached slides and drop patients with zero remaining slides."""
    kept_rows = []
    dropped_patients: List[str] = []
    dropped_slides: List[str] = []

    for row in manifest.to_dict(orient="records"):
        remote_list = row["remote_paths"].split("|")
        ok_remote = [rp for rp in remote_list if rp in local_map]
        bad_remote = [rp for rp in remote_list if rp not in local_map]
        dropped_slides.extend(bad_remote)

        if not ok_remote:
            dropped_patients.append(str(row["patient_id"]))
            continue

        row["remote_paths"] = "|".join(ok_remote)
        row["local_paths"] = "|".join(local_map[rp] for rp in ok_remote)
        row["n_slides"] = len(ok_remote)
        kept_rows.append(row)

    if dropped_slides:
        LOGGER.warning(
            "[%s] Excluded %d unavailable slide(s); dropped %d patient(s) with no remaining slides%s.",
            label,
            len(dropped_slides),
            len(dropped_patients),
            f": {dropped_patients}" if dropped_patients else "",
        )

    return pd.DataFrame(kept_rows).reset_index(drop=True)


def event_stratified_subsample(
    df: pd.DataFrame,
    max_samples: int,
    n_folds: int,
    seed: int,
) -> pd.DataFrame:
    """Select an event-stratified subset so smoke tests retain enough events for K-fold CV."""
    if max_samples <= 0 or len(df) <= max_samples:
        return df.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    events_df = df[df["event"] == 1]
    cens_df = df[df["event"] == 0]

    prop_events = int(round(max_samples * (len(events_df) / len(df))))
    target_events = min(len(events_df), max(prop_events, min(n_folds * 2, max_samples // 2)))
    target_cens = min(len(cens_df), max_samples - target_events)

    ev_idx = rng.choice(events_df.index.to_numpy(), size=target_events, replace=False)
    ce_idx = rng.choice(cens_df.index.to_numpy(), size=target_cens, replace=False)
    selected = pd.concat([df.loc[ev_idx], df.loc[ce_idx]], axis=0)
    return selected.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def assign_cv_folds(
    df: pd.DataFrame,
    n_folds: int,
    split_mode: str,
    seed: int,
) -> pd.DataFrame:
    """Assign deterministic K-fold outer test splits at patient or site-preserved (TSS) level.

    Citation:
        Howard, F. M., Dolezal, J., Kochanny, S., et al. (2021). The impact of
        site-specific digital histology signatures on deep learning model accuracy and
        bias. Nature Communications, 12, 4423. DOI: 10.1038/s41467-021-24698-1
    """
    out = df.copy().reset_index(drop=True)
    y = out["event"].to_numpy()

    if split_mode == "site_preserved":
        groups = out["tss"].to_numpy()
        n_sites = int(np.unique(groups).size)
        if n_sites >= n_folds:
            splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            split_iter = splitter.split(out, y, groups)
        else:
            LOGGER.warning(
                "Only %d unique TSS sites (< %d folds); falling back to patient-level StratifiedKFold.",
                n_sites,
                n_folds,
            )
            splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
            split_iter = splitter.split(out, y)
    elif split_mode == "patient":
        splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        split_iter = splitter.split(out, y)
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode!r}. Use 'patient' or 'site_preserved'.")

    folds = np.full(len(out), -1, dtype=np.int64)
    for fold_idx, (_, test_idx) in enumerate(split_iter):
        folds[test_idx] = fold_idx
    out["fold"] = folds
    return out


def split_dev_train_val(
    dev_df: pd.DataFrame,
    inner_val_splits: int,
    split_mode: str,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a fold's 80% dev set into 64% Train and 16% Inner-Val (event-stratified).

    Respects TSS grouping when ``split_mode == 'site_preserved'`` so hospital batch
    signatures do not leak between inner training and checkpoint selection.
    """
    dev = dev_df.reset_index(drop=True)
    y = dev["event"].to_numpy()
    min_class = int(min(np.sum(y == 1), np.sum(y == 0)))
    n_splits = max(2, min(inner_val_splits, min_class))

    if split_mode == "site_preserved" and dev["tss"].nunique() >= n_splits:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, val_idx = next(splitter.split(dev, y, dev["tss"].to_numpy()))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        train_idx, val_idx = next(splitter.split(dev, y))

    return dev.iloc[train_idx].reset_index(drop=True), dev.iloc[val_idx].reset_index(drop=True)


def prepare_cohort_manifest(cfg: ExperimentConfig, cohort: str) -> Tuple[pd.DataFrame, str]:
    """Build the patient-level TCGA manifest, download only needed .h5 files, and assign folds."""
    norm_cohort = normalize_cohort_name(cohort)
    endpoint = resolve_endpoint(norm_cohort, cfg.endpoint)
    clinical = load_cohort_clinical(cfg.data_dir, norm_cohort, endpoint)

    remote_files = list_remote_slides(cfg.hf_repo, prefix=f"TCGA/{norm_cohort}/")
    if not remote_files:
        raise RuntimeError(f"No .h5 files found under TCGA/{norm_cohort}/ in {cfg.hf_repo}.")

    allowed_sample_types = {"01", "03"}
    if cfg.include_metastatic:
        allowed_sample_types.add("06")

    patient_to_slides: Dict[str, List[ParsedTCGASlide]] = {}
    for rf in remote_files:
        parsed = parse_tcga_slide_path(rf)
        if parsed is None or not parsed.is_diagnostic or parsed.sample_type not in allowed_sample_types:
            continue
        patient_to_slides.setdefault(parsed.patient_id, []).append(parsed)

    rows = []
    for rec in clinical.itertuples(index=False):
        slides = patient_to_slides.get(rec.patient_id)
        if not slides:
            continue
        rows.append(
            {
                "cohort": norm_cohort,
                "patient_id": rec.patient_id,
                "tss": slides[0].tss,
                "time": float(rec.time),
                "event": int(rec.event),
                "endpoint": rec.endpoint,
                "n_slides": len(slides),
                "remote_paths": "|".join(s.remote_path for s in slides),
            }
        )

    manifest = pd.DataFrame(rows)
    if manifest.empty:
        raise RuntimeError(f"Zero matched patients between {cfg.hf_repo} and TCGA-CDR for {norm_cohort}.")

    manifest = event_stratified_subsample(
        manifest, max_samples=cfg.max_samples, n_folds=cfg.n_folds, seed=cfg.seed
    )

    needed_remote = [rp for rps in manifest["remote_paths"] for rp in rps.split("|")]
    LOGGER.info(
        "[%s] Caching %d .h5 slides (%d patients, %d events, endpoint=%s)...",
        norm_cohort,
        len(needed_remote),
        len(manifest),
        int(manifest["event"].sum()),
        endpoint,
    )
    local_map = _download_needed_h5(cfg, needed_remote)
    manifest = _attach_local_paths_and_filter(manifest, local_map, label=norm_cohort)
    if manifest.empty:
        raise RuntimeError(f"All slides failed to download for {norm_cohort}.")

    manifest = assign_cv_folds(
        manifest, n_folds=cfg.n_folds, split_mode=cfg.split_mode, seed=cfg.seed
    )
    return manifest, endpoint


def prepare_cptac_external_manifest(
    cfg: ExperimentConfig,
    tcga_cohort: str,
) -> Optional[Tuple[pd.DataFrame, str]]:
    """Build the untouched CPTAC external validation manifest for a matched TCGA cohort.

    CPTAC slides are never split for training or hyperparameter selection; 100% of
    matched CPTAC patients are held out for zero-shot evaluation of TCGA fold models.
    """
    cptac_cohort = matching_cptac_cohort(tcga_cohort)
    if cptac_cohort is None:
        LOGGER.info("[%s] No matched CPTAC cohort in TCGA_TO_CPTAC_MAP; skipping external test.", tcga_cohort)
        return None

    remote_files = list_remote_slides(cfg.hf_repo, prefix=f"CPTAC/{cptac_cohort}/")
    if not remote_files:
        LOGGER.warning("[%s] No .h5 files found under CPTAC/%s/ in %s.", tcga_cohort, cptac_cohort, cfg.hf_repo)
        return None

    clinical = load_cptac_clinical(cfg.data_dir, custom_csv=cfg.cptac_labels_csv)
    known_ids = set(clinical["patient_id"].tolist())

    patient_to_paths: Dict[str, List[str]] = {}
    for rf in remote_files:
        pid = match_cptac_patient_id(rf, known_ids)
        if pid is not None:
            patient_to_paths.setdefault(pid, []).append(rf)

    rows = []
    for rec in clinical.itertuples(index=False):
        paths = patient_to_paths.get(rec.patient_id)
        if not paths:
            continue
        rows.append(
            {
                "cohort": cptac_cohort,
                "patient_id": rec.patient_id,
                "tss": "CPTAC",
                "time": float(rec.time),
                "event": int(rec.event),
                "endpoint": rec.endpoint,
                "n_slides": len(paths),
                "remote_paths": "|".join(sorted(paths)),
            }
        )

    manifest = pd.DataFrame(rows)
    if manifest.empty:
        LOGGER.warning("[%s -> %s] Zero matched CPTAC patients with OS labels.", tcga_cohort, cptac_cohort)
        return None

    # Allow lightweight smoke-testing on CPTAC too when --max-samples > 0.
    manifest = event_stratified_subsample(
        manifest, max_samples=cfg.max_samples, n_folds=cfg.n_folds, seed=cfg.seed
    )

    needed_remote = [rp for rps in manifest["remote_paths"] for rp in rps.split("|")]
    LOGGER.info(
        "[External %s] Caching %d .h5 slides (%d patients, %d events, endpoint=OS)...",
        cptac_cohort,
        len(needed_remote),
        len(manifest),
        int(manifest["event"].sum()),
    )
    local_map = _download_needed_h5(cfg, needed_remote)
    manifest = _attach_local_paths_and_filter(manifest, local_map, label=f"External {cptac_cohort}")
    if manifest.empty:
        LOGGER.warning(
            "[%s -> %s] All external CPTAC slides failed to download.",
            tcga_cohort,
            cptac_cohort,
        )
        return None
    return manifest, cptac_cohort


def load_patient_bag(local_paths: List[Path]) -> Tuple[np.ndarray, np.ndarray]:
    """Load and concatenate all diagnostic slide embeddings and coords for one patient.

    When a patient has multiple slides, each subsequent slide's x-coordinates are shifted
    far past the previous slide's span so spatial k-NN and 2D grid pooling never connect
    patches from physically separate tissue sections.
    """
    feats_list: List[np.ndarray] = []
    coords_list: List[np.ndarray] = []
    x_offset = 0.0
    slide_gap = 100_000.0

    for path in local_paths:
        with h5py.File(path, "r") as handle:
            f = np.asarray(handle["features"][:], dtype=np.float32)
            if "coords" in handle:
                c = np.asarray(handle["coords"][:], dtype=np.float32)
            else:
                c = np.zeros((f.shape[0], 2), dtype=np.float32)

        if c.shape[0] > 0:
            c = c.copy()
            min_x = float(np.min(c[:, 0]))
            max_x = float(np.max(c[:, 0]))
            c[:, 0] = (c[:, 0] - min_x) + x_offset
            x_offset += max(max_x - min_x, 1.0) + slide_gap

        feats_list.append(f)
        coords_list.append(c)

    features = np.concatenate(feats_list, axis=0)
    coords = np.concatenate(coords_list, axis=0)
    return features, coords


def infer_feature_dim(manifest: pd.DataFrame) -> int:
    """Inspect the first cached .h5 file to determine patch embedding dimensionality."""
    first_path = Path(manifest.iloc[0]["local_paths"].split("|")[0])
    with h5py.File(first_path, "r") as handle:
        return int(handle["features"].shape[-1])


def compute_mean_pooled_matrix(manifest: pd.DataFrame) -> np.ndarray:
    """Compute one mean-pooled feature vector per patient for Model 0 (Ridge Cox)."""
    pooled = []
    for local_str in manifest["local_paths"]:
        paths = [Path(p) for p in local_str.split("|")]
        feats, _ = load_patient_bag(paths)
        pooled.append(feats.mean(axis=0))
    return np.stack(pooled, axis=0).astype(np.float64)


def compute_rff_kme_matrix(
    manifest: pd.DataFrame,
    rff_w: np.ndarray,
    rff_b: np.ndarray,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Compute one multi-scale RFF Kernel Mean Embedding per patient for Model 2E (HistoKernel).

    Patches are L2-normalized independently per patch before applying the deterministic
    RFF map, ensuring zero leakage across TCGA folds or external CPTAC slides while
    keeping memory bounded on large multi-slide patients.
    """
    rff_dim = int(rff_b.shape[0])
    scale = float(np.sqrt(2.0 / rff_dim))
    kmes: List[np.ndarray] = []

    for local_str in manifest["local_paths"]:
        paths = [Path(p) for p in local_str.split("|")]
        feats, _ = load_patient_bag(paths)
        n_patches = feats.shape[0]

        acc = np.zeros(rff_dim, dtype=np.float64)
        for start in range(0, n_patches, chunk_size):
            end = min(start + chunk_size, n_patches)
            block = feats[start:end]
            norms = np.linalg.norm(block, axis=1, keepdims=True)
            block_n = block / np.maximum(norms, 1e-8)
            proj = block_n @ rff_w + rff_b
            acc += np.cos(proj, dtype=np.float32).sum(axis=0, dtype=np.float64)

        kmes.append((acc / float(max(1, n_patches))) * scale)

    return np.stack(kmes, axis=0).astype(np.float64)


class WSISurvivalBagDataset(Dataset):
    """PyTorch Dataset streaming per-patient pre-extracted WSI bags from HDF5."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        bin_labels: Optional[np.ndarray] = None,
        max_patches: Optional[int] = None,
        seed: int = 42,
    ) -> None:
        self.manifest = manifest.reset_index(drop=True)
        self.bin_labels = (
            np.asarray(bin_labels, dtype=np.int64)
            if bin_labels is not None
            else np.zeros(len(self.manifest), dtype=np.int64)
        )
        self.max_patches = max_patches
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        row = self.manifest.iloc[idx]
        paths = [Path(p) for p in row["local_paths"].split("|")]
        features, coords = load_patient_bag(paths)

        # Apply the exact same patch subsampling indices to both features and coords.
        if self.max_patches is not None and features.shape[0] > self.max_patches:
            chosen = self.rng.choice(features.shape[0], size=self.max_patches, replace=False)
            features = features[chosen]
            coords = coords[chosen]

        return {
            "features": torch.from_numpy(features),
            "coords": torch.from_numpy(coords),
            "bin_label": torch.tensor(self.bin_labels[idx], dtype=torch.long),
            "event": torch.tensor(int(row["event"]), dtype=torch.float32),
            "time": float(row["time"]),
            "patient_id": str(row["patient_id"]),
        }
