"""PyTorch Tabular MLP with post-hoc Temperature Scaling and pos_weight ablation."""

import copy
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import scipy.optimize
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .baselines import ERROR_PROFILE_FEATURES
from .config import (
    DATASET_PATH,
    ECE_N_BINS,
    MLP_OUTPUT_DIR,
    SEEDS,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from .data import load_dataset, make_stratified_splits
from .metrics import (
    evaluate_predictions,
    summarize_results,
    tune_threshold_macro_f1,
)
from .preprocessing import build_continuous_scaler


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sigmoid_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid in NumPy."""
    z = np.asarray(logits, dtype=np.float64)
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def binary_nll_from_logits(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Unweighted binary negative log-likelihood from raw logits."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def fit_temperature_scaling(
    val_logits: np.ndarray,
    y_val: np.ndarray,
    log_t_bounds: tuple[float, float] = (-3.0, 3.0),
) -> tuple[float, float, float]:
    """Fit single positive scalar temperature T > 0 on validation logits (Guo et al., 2017).

    Minimizes unweighted binary NLL with respect to ``log(T)`` over a bounded
    interval ``[exp(-3), exp(3)] ≈ [0.05, 20.09]``. Because binary cross-entropy
    is convex in ``1/T``, 1D bounded optimization reliably finds the global minimum.
    """
    z = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(y_val, dtype=np.float64)
    if len(z) != len(y) or len(z) == 0:
        raise ValueError("val_logits and y_val must have identical non-zero length.")

    nll_before = binary_nll_from_logits(z, y)

    def objective(log_t: float) -> float:
        temp = float(np.exp(log_t))
        return binary_nll_from_logits(z / temp, y)

    res = scipy.optimize.minimize_scalar(
        objective,
        bounds=log_t_bounds,
        method="bounded",
        options={"xatol": 1e-6},
    )
    best_t = float(np.exp(res.x))
    nll_after = binary_nll_from_logits(z / best_t, y)
    return best_t, nll_before, nll_after


class TabularMLP(nn.Module):
    """Tabular Multi-Layer Perceptron outputting raw binary logits."""

    def __init__(
        self,
        in_features: int = 21,
        hidden_dims: tuple[int, int] = (128, 64),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        h1, h2 = hidden_dims
        self.net = nn.Sequential(
            nn.Linear(in_features, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@torch.no_grad()
def predict_logits(
    model: nn.Module,
    X_std: np.ndarray,
    device: torch.device,
    batch_size: int = 4096,
) -> np.ndarray:
    """Run batched inference returning 1D float64 raw logits."""
    model.eval()
    X_tensor = torch.from_numpy(np.asarray(X_std, dtype=np.float32))
    chunks: list[np.ndarray] = []
    for start in range(0, len(X_tensor), batch_size):
        xb = X_tensor[start : start + batch_size].to(device, non_blocking=False)
        logits = model(xb).detach().cpu().numpy().astype(np.float64)
        chunks.append(logits)
    return np.concatenate(chunks, axis=0)


def train_single_mlp(
    X_train_std: np.ndarray,
    y_train: np.ndarray,
    X_val_std: np.ndarray,
    y_val: np.ndarray,
    seed: int,
    device: torch.device,
    pos_weight: float | None = None,
    hidden_dims: tuple[int, int] = (128, 64),
    dropout: float = 0.2,
    max_epochs: int = 40,
    patience: int = 6,
    min_delta: float = 1e-5,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
) -> tuple[TabularMLP, float, int, int, list[dict[str, float | int]]]:
    """Train one TabularMLP with AdamW and validation-loss early stopping."""
    _set_seed(seed)

    model = TabularMLP(
        in_features=int(X_train_std.shape[1]),
        hidden_dims=hidden_dims,
        dropout=dropout,
    ).to(device)

    pw_tensor = None
    if pos_weight is not None:
        pw_tensor = torch.tensor(float(pos_weight), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw_tensor)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    X_tr_t = torch.from_numpy(np.asarray(X_train_std, dtype=np.float32))
    y_tr_t = torch.from_numpy(np.asarray(y_train, dtype=np.float32))
    X_va_t = torch.from_numpy(np.asarray(X_val_std, dtype=np.float32)).to(device)
    y_va_t = torch.from_numpy(np.asarray(y_val, dtype=np.float32)).to(device)

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(X_tr_t, y_tr_t),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
        drop_last=False,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict[str, float | int]] = []

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        n_seen = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=False)
            yb = yb.to(device, non_blocking=False)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch} (seed={seed}).")
            loss.backward()
            optimizer.step()
            bsz = int(len(yb))
            running_loss += float(loss.item()) * bsz
            n_seen += bsz

        train_loss = running_loss / max(n_seen, 1)

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(X_va_t), y_va_t).item())
        if not np.isfinite(val_loss):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch} (seed={seed}).")

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )

        if val_loss < best_val_loss - min_delta:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    train_time = time.perf_counter() - t0

    model.load_state_dict(best_state)
    return model, float(train_time), int(best_epoch), int(len(history)), history


def _fn_profile_row(
    seed: int,
    model_name: str,
    threshold_mode: str,
    threshold: float,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    test_prob: np.ndarray,
) -> dict[str, object] | None:
    pred = (test_prob >= threshold).astype(np.int64)
    fn_mask = (y_test == 1) & (pred == 0)
    tp_mask = (y_test == 1) & (pred == 1)
    if fn_mask.sum() == 0 or tp_mask.sum() == 0:
        return None
    profile: dict[str, object] = {
        "seed": int(seed),
        "model": model_name,
        "threshold_mode": threshold_mode,
        "threshold": float(threshold),
        "fn_count": int(fn_mask.sum()),
        "tp_count": int(tp_mask.sum()),
        "fn_rate_pct": float(fn_mask.sum() / (fn_mask.sum() + tp_mask.sum()) * 100.0),
    }
    for feat in ERROR_PROFILE_FEATURES:
        vals = X_test[feat].to_numpy(dtype=float)
        profile[f"fn_{feat}_mean"] = float(vals[fn_mask].mean())
        profile[f"tp_{feat}_mean"] = float(vals[tp_mask].mean())
    return profile


def run_mlp_experiments(
    csv_path: Path = DATASET_PATH,
    out_dir: Path = MLP_OUTPUT_DIR,
    seeds: tuple[int, ...] = SEEDS,
    prefer_cuda: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run 5-seed PyTorch MLP experiments (unweighted + pos_weight) with Temperature Scaling."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _select_device(prefer_cuda=prefer_cuda)

    X, y_binary, _ = load_dataset(csv_path)
    y_all = y_binary.to_numpy(dtype=np.int64)

    per_seed_rows: list[dict[str, object]] = []
    temp_rows: list[dict[str, object]] = []
    fn_rows: list[dict[str, object]] = []
    curve_rows_seed42: list[dict[str, object]] = []
    probs_seed42: dict[str, np.ndarray] = {}
    y_test_seed42: np.ndarray | None = None
    split_sizes: dict[str, int] = {}

    for seed in seeds:
        train_idx, val_idx, test_idx = make_stratified_splits(
            X, y_all, seed=seed, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO
        )
        if not split_sizes:
            split_sizes = {
                "train": int(len(train_idx)),
                "val": int(len(val_idx)),
                "test": int(len(test_idx)),
            }

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]
        X_test = X.iloc[test_idx]
        y_train = y_all[train_idx]
        y_val = y_all[val_idx]
        y_test = y_all[test_idx]

        # Fit StandardScaler strictly on Train (identical to LogisticRegression)
        scaler = build_continuous_scaler().fit(X_train.to_numpy(dtype=float))
        X_train_std = scaler.transform(X_train.to_numpy(dtype=float))
        X_val_std = scaler.transform(X_val.to_numpy(dtype=float))
        X_test_std = scaler.transform(X_test.to_numpy(dtype=float))

        if seed == seeds[0]:
            y_test_seed42 = y_test.copy()

        n_pos = int((y_train == 1).sum())
        n_neg = int((y_train == 0).sum())
        pos_weight_val = float(n_neg / n_pos)

        variants = (
            ("MLP (PyTorch)", "MLP + Temp. Scaling", None),
            ("MLP (pos_weight)", "MLP (pos_weight) + Temp. Scaling", pos_weight_val),
        )

        for raw_name, ts_name, pw in variants:
            model, train_time, best_epoch, epochs_ran, history = train_single_mlp(
                X_train_std=X_train_std,
                y_train=y_train,
                X_val_std=X_val_std,
                y_val=y_val,
                seed=seed,
                device=device,
                pos_weight=pw,
            )

            if seed == seeds[0]:
                for h in history:
                    curve_rows_seed42.append({"variant": raw_name, **h})

            val_logits = predict_logits(model, X_val_std, device=device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            test_logits = predict_logits(model, X_test_std, device=device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            infer_time = time.perf_counter() - t1

            temp_t, nll_before, nll_after = fit_temperature_scaling(val_logits, y_val)
            temp_rows.append(
                {
                    "seed": int(seed),
                    "model_raw": raw_name,
                    "model_ts": ts_name,
                    "pos_weight": float(pw) if pw is not None else 1.0,
                    "temperature_T": temp_t,
                    "val_nll_before_ts": nll_before,
                    "val_nll_after_ts": nll_after,
                    "val_nll_delta": nll_after - nll_before,
                    "best_epoch": best_epoch,
                    "epochs_ran": epochs_ran,
                    "device": str(device),
                }
            )

            val_prob_raw = sigmoid_np(val_logits)
            test_prob_raw = sigmoid_np(test_logits)
            val_prob_ts = sigmoid_np(val_logits / temp_t)
            test_prob_ts = sigmoid_np(test_logits / temp_t)

            if not (
                np.all(np.isfinite(test_prob_raw))
                and np.all(np.isfinite(test_prob_ts))
            ):
                raise RuntimeError(f"Non-finite probabilities in {raw_name} (seed={seed}).")

            if seed == seeds[0]:
                probs_seed42[raw_name] = test_prob_raw.copy()
                probs_seed42[ts_name] = test_prob_ts.copy()

            for model_name, v_prob, t_prob in (
                (raw_name, val_prob_raw, test_prob_raw),
                (ts_name, val_prob_ts, test_prob_ts),
            ):
                tau_star, val_best_f1 = tune_threshold_macro_f1(y_val, v_prob)
                for mode, thr in (("default_0.50", 0.50), ("val_tuned_f1", tau_star)):
                    metrics = evaluate_predictions(y_test, t_prob, threshold=thr, n_bins=ECE_N_BINS)
                    per_seed_rows.append(
                        {
                            "seed": int(seed),
                            "model": model_name,
                            "threshold_mode": mode,
                            "val_macro_f1_at_tau": float(val_best_f1) if mode == "val_tuned_f1" else np.nan,
                            **metrics,
                            "train_time_sec": train_time,
                            "infer_time_sec": infer_time,
                        }
                    )
                    if model_name in ("MLP (PyTorch)", "MLP + Temp. Scaling"):
                        fn_row = _fn_profile_row(
                            seed=seed,
                            model_name=model_name,
                            threshold_mode=mode,
                            threshold=thr,
                            X_test=X_test,
                            y_test=y_test,
                            test_prob=t_prob,
                        )
                        if fn_row is not None:
                            fn_rows.append(fn_row)

        print(f"  [MLP] Seed {seed} completed on {device} (pos_weight={pos_weight_val:.4f}).")

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(out_dir / "per_seed_results.csv", index=False)

    summary_df = summarize_results(per_seed_df, group_cols=("model", "threshold_mode"))
    summary_df.to_csv(out_dir / "summary_results.csv", index=False)

    temp_df = pd.DataFrame(temp_rows)
    temp_df.to_csv(out_dir / "temperature_summary.csv", index=False)

    pd.DataFrame(curve_rows_seed42).to_csv(out_dir / "training_curves_seed42.csv", index=False)

    fn_seed_df = pd.DataFrame(fn_rows)
    fn_seed_df.to_csv(out_dir / "fn_error_analysis_per_seed.csv", index=False)

    agg_cols = ["threshold", "fn_count", "tp_count", "fn_rate_pct"]
    for feat in ERROR_PROFILE_FEATURES:
        agg_cols.extend([f"fn_{feat}_mean", f"tp_{feat}_mean"])
    fn_agg_rows: list[dict[str, object]] = []
    for (m_name, t_mode), grp in fn_seed_df.groupby(["model", "threshold_mode"], sort=False):
        r: dict[str, object] = {"model": m_name, "threshold_mode": t_mode, "n_seeds": int(len(grp))}
        for c in agg_cols:
            vals = grp[c].to_numpy(dtype=float)
            r[f"{c}_mean"] = float(vals.mean())
            r[f"{c}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        fn_agg_rows.append(r)
    fn_summary_df = pd.DataFrame(fn_agg_rows)
    fn_summary_df.to_csv(out_dir / "fn_error_analysis.csv", index=False)

    assert y_test_seed42 is not None
    np.savez_compressed(
        out_dir / "seed42_test_probs.npz",
        y_test=y_test_seed42,
        mlp_raw=probs_seed42["MLP (PyTorch)"],
        mlp_ts=probs_seed42["MLP + Temp. Scaling"],
        mlp_pw_raw=probs_seed42["MLP (pos_weight)"],
        mlp_pw_ts=probs_seed42["MLP (pos_weight) + Temp. Scaling"],
    )

    metadata = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_used": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "scipy_version": scipy.__version__,
        "architecture": "21 -> Linear(128)+BN+ReLU+Dropout(0.2) -> Linear(64)+BN+ReLU+Dropout(0.2) -> Linear(1)",
        "optimizer": "AdamW(lr=1e-3, weight_decay=1e-4)",
        "batch_size": 512,
        "max_epochs": 40,
        "early_stopping_patience": 6,
        "temperature_scaling": "1D bounded scalar optimization minimizing unweighted val NLL (log_T in [-3, 3])",
        "seeds": list(seeds),
        "split_ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "split_sizes": split_sizes,
        "ece_n_bins": ECE_N_BINS,
    }
    (out_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    return per_seed_df, summary_df, temp_df
