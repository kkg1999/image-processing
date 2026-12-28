"""Configuration, pan-TCGA/CPTAC mapping, and OS-invariant runtime helpers."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

# Pre-extracted CONCH v1.5 features (512x512 patches @ 20x, 768-dim + level-0 coords).
# Feature dataset (TCGA + CPTAC + GTEx): https://huggingface.co/datasets/sofieneb/conch_v15_features
# CONCH: Lu et al., Nature Medicine 30, 863-874 (2024). DOI: 10.1038/s41591-024-02856-4
# CONCH v1.5 / TITAN: Ding et al., Nature Medicine 31, 3749-3761 (2025).
#                     DOI: 10.1038/s41591-025-03982-3
DEFAULT_HF_REPO = "sofieneb/conch_v15_features"

# Curated TCGA Pan-Cancer Clinical Data Resource (TCGA-CDR) hosted on UCSC Xena.
# Liu et al., Cell 173(2), 400-416.e11 (2018). DOI: 10.1016/j.cell.2018.02.052
TCGA_CDR_URL = (
    "https://pancanatlas.xenahubs.net/"
    "download/Survival_SupplementalTable_S1_20171025_xena_sp"
)

# Open-access NCI GDC REST API for CPTAC-2 / CPTAC-3 clinical survival data.
# GDC: Grossman et al., NEJM 375, 1109-1112 (2016). DOI: 10.1056/NEJMp1607591
# CPTAC: Edwards et al., J. Proteome Res. 14(6), 2707-2713 (2015). DOI: 10.1021/pr501254j
GDC_CASES_URL = "https://api.gdc.cancer.gov/cases"

# Endpoint recommendations per TCGA-CDR Table 3 (Liu et al., Cell 2018).
PFI_RECOMMENDED_COHORTS = frozenset(
    {"BRCA", "DLBC", "LGG", "PCPG", "PRAD", "READ", "TGCT", "THCA", "THYM"}
)

# Verified TCGA -> CPTAC folder pairs inside sofieneb/*_features repos.
# Primary 5 survival pairs: KIRC->CCRCC, LUAD->LUAD, HNSC->HNSC, PAAD->PDA, LUSC->LSCC.
TCGA_TO_CPTAC_MAP: Dict[str, str] = {
    "TCGA-KIRC": "CPTAC_CCRCC",
    "TCGA-LUAD": "CPTAC_LUAD",
    "TCGA-HNSC": "CPTAC_HNSCC",
    "TCGA-PAAD": "CPTAC_PDA",
    "TCGA-LUSC": "CPTAC_LSCC",
    "TCGA-GBM": "CPTAC_GBM",
    "TCGA-BRCA": "CPTAC_BRCA",
    "TCGA-COAD": "CPTAC_COAD",
    "TCGA-UCEC": "CPTAC_UCEC",
}


def normalize_cohort_name(cohort: str) -> str:
    """Normalize 'BRCA' or 'TCGA-BRCA' to 'TCGA-BRCA'."""
    cleaned = cohort.strip().upper()
    return cleaned if cleaned.startswith("TCGA-") else f"TCGA-{cleaned}"


def short_cohort_name(cohort: str) -> str:
    """Convert 'TCGA-BRCA' to 'BRCA' to match TCGA-CDR abbreviations."""
    return normalize_cohort_name(cohort).removeprefix("TCGA-")


def resolve_endpoint(cohort: str, endpoint_mode: str) -> str:
    """Resolve 'recommended', 'OS', or 'PFI' into a concrete TCGA-CDR endpoint."""
    mode = endpoint_mode.strip().upper()
    if mode in {"OS", "PFI"}:
        return mode
    if mode == "RECOMMENDED":
        abbr = short_cohort_name(cohort)
        return "PFI" if abbr in PFI_RECOMMENDED_COHORTS else "OS"
    raise ValueError(f"Unsupported endpoint mode: {endpoint_mode!r}")


def matching_cptac_cohort(tcga_cohort: str) -> Optional[str]:
    """Return the matched CPTAC folder name for a TCGA cohort, or None if unpaired."""
    return TCGA_TO_CPTAC_MAP.get(normalize_cohort_name(tcga_cohort))


def select_device(requested: str = "auto") -> torch.device:
    """Select accelerator in an OS-invariant way: CUDA -> Apple MPS -> CPU."""
    req = requested.strip().lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(req)


def set_seed(seed: int) -> None:
    """Set deterministic RNG seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_text(path: Path, content: str) -> None:
    """Write text atomically using a temporary sibling file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


@dataclass
class ExperimentConfig:
    """Central configuration for multi-cohort TCGA CV + CPTAC external validation."""

    cohorts: List[str] = field(
        default_factory=lambda: ["TCGA-KIRC", "TCGA-LUAD", "TCGA-HNSC", "TCGA-PAAD", "TCGA-LUSC"]
    )
    models: List[str] = field(
        default_factory=lambda: [
            "mean_cox",
            "abmil",
            "transmil",
            "s4mil",
            "acmil",
            "wikg",
            "histokernel",
            "sral",
            "pointmlp",
            "litept",
        ]
    )
    hf_repo: str = DEFAULT_HF_REPO
    endpoint: str = "OS"            # Use "OS" for matched TCGA -> CPTAC external validation
    split_mode: str = "patient"     # "patient" or "site_preserved"
    n_folds: int = 5
    inner_val_splits: int = 5       # 1/5 of 80% dev = 16% inner-val, 64% train, 20% internal test
    max_samples: int = 0            # 0 = full cohort; >0 = event-stratified subset
    include_metastatic: bool = False

    # External validation settings
    external_cptac: bool = False
    cptac_labels_csv: Optional[Path] = None  # Optional override (e.g., Patho-Bench or PDC CSV)

    # Model & training hyperparameters
    n_bins: int = 4
    nll_alpha: float = 0.15
    sral_aux_weight: float = 0.1
    acmil_aux_weight: float = 0.5
    hidden_dim: int = 256
    dropout: float = 0.25
    max_patches_train: int = 2048
    epochs: int = 25
    patience: int = 7
    lr: float = 2e-4
    weight_decay: float = 1e-3
    grad_accum_steps: int = 16
    cox_l2_grid: List[float] = field(default_factory=lambda: [1e-2, 1e-1, 1.0, 10.0, 100.0])
    histokernel_rff_dim: int = 1536
    histokernel_sigma_mults: List[float] = field(default_factory=lambda: [0.25, 1.0, 4.0])

    # Runtime & paths
    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
    device: str = "auto"
    seed: int = 42
    resume: bool = True

    def feature_cache_dir(self) -> Path:
        return self.data_dir / self.hf_repo.replace("/", "_")
