"""
HCC Survival Prediction using TabM with Cox Partial Likelihood Loss
====================================================================
Builds two separate survival models:
  - OS model  : uses OS_time  / OS_status  as time / event
  - PFS model : uses PFS_time / PFS_status as time / event

Data splits (driven by the 'Center' column):
  - Center == 1 : 80 % training, 20 % internal validation (random, seed=42)
  - Center == 2 : external test set 1
  - Center == 3 : external test set 2

PatientID is kept only for identifying rows in the saved risk-score files.
Center is not used as a model feature.
All remaining columns are treated as model features.

Outputs (written to <DATA_DIR>/results/):
  OS_risk_scores_internal.csv
  OS_risk_scores_external_center2.csv
  OS_risk_scores_external_center3.csv
  PFS_risk_scores_internal.csv
  PFS_risk_scores_external_center2.csv
  PFS_risk_scores_external_center3.csv
  training_summary.txt
  {OS,PFS}_model_weights.pt

Usage:
  python HCC_TabM_Survival.py [data_csv_path]
"""

import os
import sys
import warnings
import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ── optional: lifelines for C-index ───────────────────────────────────────────
try:
    from lifelines.utils import concordance_index as lifelines_cindex
    _HAS_LIFELINES = True
except ImportError:  # pragma: no cover
    _HAS_LIFELINES = False

# ── optional: tabm package ────────────────────────────────────────────────────
try:
    from tabm import TabM  # pip install tabm
    _HAS_TABM = True
except ImportError:  # pragma: no cover
    _HAS_TABM = False

# ==============================================================================
# Configuration
# ==============================================================================

DEFAULT_DATA_PATH = Path("/nas_3/LBX/hcc_tumor/clinical_HCC.csv")

SEED                = 42
TRAIN_VAL_RATIO     = 0.8        # fraction used for training within Center==1
BATCH_SIZE          = 64
INFERENCE_BATCH_SIZE = 512       # larger batches are fine at inference time
MAX_EPOCHS          = 200
PATIENCE            = 20         # early-stopping patience (based on val C-index)
LR                  = 1e-3
WEIGHT_DECAY        = 1e-5
K_ENSEMBLE          = 32         # TabM ensemble size (k)

# Fallback MLP settings (used when tabm package is unavailable)
MLP_HIDDEN  = [256, 128, 64]
MLP_DROPOUT = 0.1

# Columns that are *not* model features
NON_FEATURE_COLS = {
    "PatientID", "Center",
    "OS_time",  "OS_status",
    "PFS_time", "PFS_status",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================================================================
# Reproducibility
# ==============================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==============================================================================
# Cox Partial-Likelihood Loss (Breslow tie-handling)
# ==============================================================================

def cox_partial_log_likelihood_loss(
    risk_scores: torch.Tensor,
    times: torch.Tensor,
    events: torch.Tensor,
) -> torch.Tensor:
    """
    Negative Cox partial log-likelihood (Breslow approximation for ties).

    Parameters
    ----------
    risk_scores : (N,) – predicted log-hazard (one scalar per sample)
    times       : (N,) – observed survival times
    events      : (N,) – event indicator  (1 = event occurred, 0 = censored)

    Returns
    -------
    Scalar loss (negative partial log-likelihood averaged over events).
    """
    n_events = events.sum()
    if n_events == 0:
        return torch.tensor(0.0, device=risk_scores.device, requires_grad=True)

    # Sort samples by descending survival time
    sort_idx    = torch.argsort(times, descending=True)
    risk_sorted = risk_scores[sort_idx]
    events_sorted = events[sort_idx]

    # log of cumulative sum of exp(risk) (numerically stable via log-sum-exp trick)
    # torch.logcumsumexp is available since PyTorch 1.10;
    # provide a manual fallback for older versions.
    if hasattr(torch, "logcumsumexp"):
        log_cumsum_risk = torch.logcumsumexp(risk_sorted, dim=0)
    else:
        # Manual stable log-cumsum-exp
        max_r = risk_sorted.max()
        log_cumsum_risk = (
            (risk_sorted - max_r).exp().cumsum(dim=0).log() + max_r
        )

    uncensored_ll = risk_sorted - log_cumsum_risk
    loss = -(uncensored_ll * events_sorted).sum() / n_events
    return loss


# ==============================================================================
# Concordance Index
# ==============================================================================

def compute_cindex(
    risk_scores: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> float:
    """Return Harrell's C-index (higher = better)."""
    if _HAS_LIFELINES:
        try:
            # lifelines expects higher risk → shorter time → negative risk_scores
            return float(lifelines_cindex(times, -risk_scores, events))
        except Exception:
            pass
    # Naïve O(N²) fallback.
    # Convention: higher risk_score → shorter survival (more hazardous).
    # A pair (i, j) is comparable when events[i]=1 and times[i] < times[j].
    # It is concordant when risk_scores[i] > risk_scores[j].
    concordant = 0.0
    total = 0.0
    n = len(times)
    for i in range(n):
        if events[i] == 0:
            continue
        for j in range(n):
            if times[j] <= times[i]:  # keep only j's with strictly longer survival
                continue
            total += 1
            if risk_scores[i] > risk_scores[j]:
                concordant += 1
            elif risk_scores[i] == risk_scores[j]:
                concordant += 0.5
    return concordant / total if total > 0 else 0.5


# ==============================================================================
# Models
# ==============================================================================

class SurvivalMLP(nn.Module):
    """Simple MLP that outputs a single risk score per sample (fallback model)."""

    def __init__(self, n_features: int,
                 hidden_dims: Optional[List[int]] = None,
                 dropout: float = MLP_DROPOUT) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = MLP_HIDDEN
        layers: List[nn.Module] = []
        in_dim = n_features
        for h in hidden_dims:
            layers += [
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)  # (B,)


class TabMSurvival(nn.Module):
    """TabM model adapted for survival analysis (outputs averaged risk score)."""

    def __init__(self, n_features: int, k: int = K_ENSEMBLE) -> None:
        super().__init__()
        if not _HAS_TABM:
            raise RuntimeError(
                "tabm package is not installed. "
                "Run `pip install tabm` or use the MLP fallback."
            )
        self.k = k
        self.tabm = TabM.make(n_num_features=n_features, d_out=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Inference: return average risk over ensemble members → (B,)."""
        out = self.tabm(x)          # (B, k, 1)
        return out.mean(dim=1).squeeze(-1)  # (B,)

    def forward_ensemble(self, x: torch.Tensor) -> torch.Tensor:
        """Training: return all k risk scores → (B, k)."""
        out = self.tabm(x)          # (B, k, 1)
        return out.squeeze(-1)      # (B, k)


def build_model(n_features: int) -> nn.Module:
    """Instantiate the best available survival model."""
    if _HAS_TABM:
        try:
            model = TabMSurvival(n_features).to(DEVICE)
            print(f"  Using TabM model (k={K_ENSEMBLE}, device={DEVICE})")
            return model
        except Exception as exc:
            warnings.warn(f"TabM instantiation failed ({exc}). Falling back to MLP.")
    model = SurvivalMLP(n_features).to(DEVICE)
    print(f"  Using fallback MLP model (device={DEVICE})")
    return model


# ==============================================================================
# Training utilities
# ==============================================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
) -> float:
    """Run one training epoch and return the average loss."""
    model.train()
    total_loss = 0.0

    for x_batch, t_batch, e_batch in loader:
        x_batch = x_batch.to(DEVICE)
        t_batch = t_batch.to(DEVICE)
        e_batch = e_batch.to(DEVICE)

        optimizer.zero_grad()

        if isinstance(model, TabMSurvival):
            # Compute Cox loss for each ensemble member, then average
            scores_k = model.forward_ensemble(x_batch)  # (B, k)
            loss = torch.stack([
                cox_partial_log_likelihood_loss(
                    scores_k[:, i], t_batch, e_batch
                )
                for i in range(scores_k.shape[1])
            ]).mean()
        else:
            scores = model(x_batch)
            loss = cox_partial_log_likelihood_loss(scores, t_batch, e_batch)

        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(x_batch)

    return total_loss / max(len(loader.dataset), 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    x_tensor: torch.Tensor,
    times: np.ndarray,
    events: np.ndarray,
) -> float:
    """Return C-index on a given split."""
    model.eval()
    scores = model(x_tensor.to(DEVICE)).cpu().numpy()
    return compute_cindex(scores, times, events)


@torch.no_grad()
def predict_risk(model: nn.Module, x_tensor: torch.Tensor) -> np.ndarray:
    """Return risk scores for all samples (batched for memory efficiency)."""
    model.eval()
    loader = DataLoader(TensorDataset(x_tensor), batch_size=INFERENCE_BATCH_SIZE, shuffle=False)
    preds: List[np.ndarray] = []
    for (xb,) in loader:
        preds.append(model(xb.to(DEVICE)).cpu().numpy())
    return np.concatenate(preds)


# ==============================================================================
# Full training pipeline for one survival target (OS or PFS)
# ==============================================================================

def run_survival_model(
    target_prefix: str,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_ext2: pd.DataFrame,
    df_ext3: pd.DataFrame,
    feature_cols: List[str],
    output_dir: Path,
    summary_lines: List[str],
) -> None:
    """Train and evaluate a TabM/MLP survival model for OS or PFS."""

    time_col  = f"{target_prefix}_time"
    event_col = f"{target_prefix}_status"

    print(f"\n{'='*60}")
    print(f"  Training {target_prefix} model")
    print(f"  Features : {len(feature_cols)}")
    print(f"  Train    : {len(df_train)}   Val: {len(df_val)}")
    print(f"  Ext-C2   : {len(df_ext2)}   Ext-C3: {len(df_ext3)}")
    print(f"{'='*60}")

    set_seed(SEED)

    # ── Preprocessing: impute with training median, then standardise ──────────
    scaler        = StandardScaler()
    train_medians = df_train[feature_cols].median()

    def prepare(df: pd.DataFrame, fit: bool) -> np.ndarray:
        X = df[feature_cols].copy().fillna(train_medians)
        X_arr = X.values.astype(np.float32)
        if fit:
            return scaler.fit_transform(X_arr)
        return scaler.transform(X_arr)

    X_train = prepare(df_train, fit=True)
    X_val   = prepare(df_val,   fit=False)
    X_ext2  = prepare(df_ext2,  fit=False)
    X_ext3  = prepare(df_ext3,  fit=False)

    t_train = df_train[time_col].values.astype(np.float32)
    e_train = df_train[event_col].values.astype(np.float32)
    t_val   = df_val[time_col].values.astype(np.float32)
    e_val   = df_val[event_col].values.astype(np.float32)

    # ── PyTorch tensors & DataLoader ──────────────────────────────────────────
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    t_train_t = torch.tensor(t_train, dtype=torch.float32)
    e_train_t = torch.tensor(e_train, dtype=torch.float32)
    X_val_t   = torch.tensor(X_val,   dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(X_train_t, t_train_t, e_train_t),
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=False,
    )

    # ── Model & optimiser ─────────────────────────────────────────────────────
    model     = build_model(len(feature_cols))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    # ReduceLROnPlateau adapts naturally to early stopping (no T_max mismatch)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=PATIENCE // 2, min_lr=1e-6
    )

    # ── Training with early stopping (monitor validation C-index) ────────────
    best_cindex: float = -float("inf")
    best_state  = None
    no_improve  = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer)
        val_cindex = evaluate(model, X_val_t, t_val, e_val)
        scheduler.step(val_cindex)

        if val_cindex > best_cindex:
            best_cindex = val_cindex
            best_state  = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve  = 0
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:4d} | loss={train_loss:.4f}"
                f" | val_cindex={val_cindex:.4f} | best={best_cindex:.4f}"
            )

        if no_improve >= PATIENCE:
            print(f"  Early stopping at epoch {epoch}.")
            break

    # ── Restore best weights ──────────────────────────────────────────────────
    if best_state is not None:
        model.load_state_dict(best_state)

    # ── Final evaluation ──────────────────────────────────────────────────────
    final_val_ci = evaluate(model, X_val_t, t_val, e_val)

    X_ext2_t = torch.tensor(X_ext2, dtype=torch.float32)
    t_ext2   = df_ext2[time_col].values.astype(np.float32)
    e_ext2   = df_ext2[event_col].values.astype(np.float32)
    ext2_ci  = evaluate(model, X_ext2_t, t_ext2, e_ext2) if len(df_ext2) > 0 else float("nan")

    X_ext3_t = torch.tensor(X_ext3, dtype=torch.float32)
    t_ext3   = df_ext3[time_col].values.astype(np.float32)
    e_ext3   = df_ext3[event_col].values.astype(np.float32)
    ext3_ci  = evaluate(model, X_ext3_t, t_ext3, e_ext3) if len(df_ext3) > 0 else float("nan")

    summary = (
        f"{target_prefix} | Best val C-index: {best_cindex:.4f} | "
        f"Final val C-index: {final_val_ci:.4f} | "
        f"Ext-Center2 C-index: {ext2_ci:.4f} | "
        f"Ext-Center3 C-index: {ext3_ci:.4f}"
    )
    print(f"\n  {summary}")
    summary_lines.append(summary)

    # ── Save risk scores ──────────────────────────────────────────────────────
    def save_risk_scores(
        df_subset: pd.DataFrame,
        X_scaled: np.ndarray,
        split_name: str,
    ) -> None:
        rs = predict_risk(model, torch.tensor(X_scaled, dtype=torch.float32))
        out_df = pd.DataFrame({
            "PatientID":  df_subset["PatientID"].values,
            "risk_score": rs,
            time_col:     df_subset[time_col].values,
            event_col:    df_subset[event_col].values,
        })
        fname = output_dir / f"{target_prefix}_risk_scores_{split_name}.csv"
        out_df.to_csv(fname, index=False)
        print(f"  Saved: {fname}")

    # Save internal (train + val) risk scores
    X_internal  = np.concatenate([X_train, X_val], axis=0)
    df_internal = pd.concat([df_train, df_val], axis=0).reset_index(drop=True)
    save_risk_scores(df_internal, X_internal, "internal")
    save_risk_scores(df_ext2, X_ext2, "external_center2")
    save_risk_scores(df_ext3, X_ext3, "external_center3")

    # ── Save model weights ────────────────────────────────────────────────────
    weights_path = output_dir / f"{target_prefix}_model_weights.pt"
    torch.save(model.state_dict(), weights_path)
    print(f"  Saved model weights: {weights_path}")


# ==============================================================================
# Main entry point
# ==============================================================================

def main() -> None:
    # Allow overriding the data path via command-line argument
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA_PATH
    output_dir = data_path.parent / "results"

    set_seed(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    print(f"Loading data: {data_path}")
    df = pd.read_csv(data_path)
    print(f"  Shape   : {df.shape}")
    print(f"  Columns : {list(df.columns)}")

    required_cols = {"PatientID", "Center",
                     "OS_time", "OS_status",
                     "PFS_time", "PFS_status"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    # ── Feature columns (everything that is not metadata / outcome) ───────────
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    print(f"  Features ({len(feature_cols)}): {feature_cols}")

    # ── Data splits by Center ─────────────────────────────────────────────────
    df_center1 = df[df["Center"] == 1].reset_index(drop=True)
    df_center2 = df[df["Center"] == 2].reset_index(drop=True)
    df_center3 = df[df["Center"] == 3].reset_index(drop=True)

    print(f"\nCenter 1 : {len(df_center1)} samples  (train + val)")
    print(f"Center 2 : {len(df_center2)} samples  (external test 1)")
    print(f"Center 3 : {len(df_center3)} samples  (external test 2)")

    if len(df_center1) == 0:
        raise ValueError("No samples found for Center==1.")

    # Stratified 80/20 split within Center==1 (stratify by OS_status)
    try:
        df_train, df_val = train_test_split(
            df_center1,
            train_size=TRAIN_VAL_RATIO,
            random_state=SEED,
            stratify=df_center1["OS_status"],
        )
    except ValueError:
        # Fallback without stratification if class imbalance is too extreme
        df_train, df_val = train_test_split(
            df_center1,
            train_size=TRAIN_VAL_RATIO,
            random_state=SEED,
        )

    df_train = df_train.reset_index(drop=True)
    df_val   = df_val.reset_index(drop=True)
    print(f"  → Train: {len(df_train)}   Val: {len(df_val)}")

    summary_lines: List[str] = []

    # ── OS model ──────────────────────────────────────────────────────────────
    run_survival_model(
        target_prefix="OS",
        df_train=df_train,
        df_val=df_val,
        df_ext2=df_center2,
        df_ext3=df_center3,
        feature_cols=feature_cols,
        output_dir=output_dir,
        summary_lines=summary_lines,
    )

    # ── PFS model ─────────────────────────────────────────────────────────────
    run_survival_model(
        target_prefix="PFS",
        df_train=df_train,
        df_val=df_val,
        df_ext2=df_center2,
        df_ext3=df_center3,
        feature_cols=feature_cols,
        output_dir=output_dir,
        summary_lines=summary_lines,
    )

    # ── Write training summary ────────────────────────────────────────────────
    summary_path = output_dir / "training_summary.txt"
    with open(summary_path, "w") as fh:
        fh.write("HCC Survival Prediction — TabM with Cox Partial Likelihood Loss\n")
        fh.write("=" * 65 + "\n")
        fh.write(f"Data file : {data_path}\n")
        fh.write(f"Features  : {feature_cols}\n\n")
        fh.write(f"Train samples   : {len(df_train)}\n")
        fh.write(f"Val samples     : {len(df_val)}\n")
        fh.write(f"Ext-Center2     : {len(df_center2)}\n")
        fh.write(f"Ext-Center3     : {len(df_center3)}\n\n")
        for line in summary_lines:
            fh.write(line + "\n")
    print(f"\nSummary written to: {summary_path}")
    print("Done.")


if __name__ == "__main__":
    main()
