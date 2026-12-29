"""Profile-overlap audit and 5-seed sensitivity experiments (group-by-profile & deduplicated)."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB

from .bayesian_network import (
    _USE_PGMPY_V1_API,
    BICScoreClass,
    BNModelClass,
    predict_proba_bn_exact,
)
from .config import (
    ALL_FEATURES,
    COMPARISON_OUTPUT_DIR,
    DATASET_PATH,
    ECE_N_BINS,
    SEEDS,
    TARGET_BINARY,
    TEST_RATIO,
    TRAIN_RATIO,
    VAL_RATIO,
)
from .data import load_dataset, make_stratified_splits
from .metrics import evaluate_predictions, summarize_results, tune_threshold_macro_f1
from .mlp import _select_device, fit_temperature_scaling, predict_logits, sigmoid_np, train_single_mlp
from .preprocessing import ClinicalDiscretizer, build_continuous_scaler

if _USE_PGMPY_V1_API:
    from pgmpy.causal_discovery import HillClimbSearch as NewHillClimbSearch
    from pgmpy.parameter_estimator import DiscreteBayesianEstimator
else:  # pragma: no cover
    from pgmpy.estimators import BayesianEstimator, HillClimbSearch


def make_group_by_profile_splits(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    seed: int,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split rows so no identical 21-feature profile appears across Train/Val/Test."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0.")

    y_arr = np.asarray(y, dtype=np.int64)
    gids = X.groupby(list(X.columns), sort=False).ngroup().to_numpy(dtype=np.int64)
    n_groups = int(gids.max()) + 1

    # Stratify unique profile groups by whether they contain any positive case.
    group_has_pos = np.zeros(n_groups, dtype=np.int64)
    np.maximum.at(group_has_pos, gids, y_arr)

    unique_gids = np.arange(n_groups, dtype=np.int64)
    temp_ratio = val_ratio + test_ratio
    tr_g, tmp_g = train_test_split(
        unique_gids,
        test_size=temp_ratio,
        stratify=group_has_pos,
        random_state=seed,
    )
    va_g, te_g = train_test_split(
        tmp_g,
        test_size=test_ratio / temp_ratio,
        stratify=group_has_pos[tmp_g],
        random_state=seed,
    )

    tr_set = set(map(int, tr_g))
    va_set = set(map(int, va_g))
    te_set = set(map(int, te_g))
    assert tr_set.isdisjoint(va_set) and tr_set.isdisjoint(te_set) and va_set.isdisjoint(te_set)

    tr_mask = np.isin(gids, tr_g)
    va_mask = np.isin(gids, va_g)
    te_mask = np.isin(gids, te_g)

    train_idx = np.sort(np.nonzero(tr_mask)[0])
    val_idx = np.sort(np.nonzero(va_mask)[0])
    test_idx = np.sort(np.nonzero(te_mask)[0])

    assert len(train_idx) + len(val_idx) + len(test_idx) == len(X)
    return train_idx, val_idx, test_idx


def measure_profile_overlap(
    X: pd.DataFrame,
    y_binary: pd.Series | np.ndarray,
    y_raw: pd.Series | np.ndarray,
    seeds: tuple[int, ...] = SEEDS,
) -> pd.DataFrame:
    """Quantify duplicate rows, conflicting-label profiles, and Train-Test profile overlap."""
    y_bin = np.asarray(y_binary, dtype=np.int64)
    y_r = np.asarray(y_raw, dtype=np.int64)

    full_df = X.copy()
    full_df["_y_raw"] = y_r
    n_exact_dup_22 = int(full_df.duplicated(keep="first").sum())
    n_unique_22 = int(len(full_df) - n_exact_dup_22)

    gids = X.groupby(list(X.columns), sort=False).ngroup().to_numpy(dtype=np.int64)
    n_unique_21 = int(gids.max()) + 1
    n_feat_dup_21 = int(len(X) - n_unique_21)

    group_min = np.ones(n_unique_21, dtype=np.int64)
    group_max = np.zeros(n_unique_21, dtype=np.int64)
    np.minimum.at(group_min, gids, y_bin)
    np.maximum.at(group_max, gids, y_bin)
    n_conflict_profiles = int((group_min != group_max).sum())
    conflict_mask = (group_min != group_max)[gids]
    n_conflict_rows = int(conflict_mask.sum())

    rows: list[dict[str, object]] = []
    for seed in seeds:
        tr_idx, _, te_idx = make_stratified_splits(
            X, y_bin, seed=seed, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO
        )
        tr_gids = set(map(int, gids[tr_idx]))
        te_gids = gids[te_idx]
        te_in_tr = np.fromiter((int(g) in tr_gids for g in te_gids), dtype=bool, count=len(te_idx))
        y_te = y_bin[te_idx]
        pos_mask = y_te == 1
        neg_mask = y_te == 0

        rows.append(
            {
                "seed": int(seed),
                "n_total": int(len(X)),
                "n_unique_22": n_unique_22,
                "n_exact_dup_22": n_exact_dup_22,
                "n_unique_21": n_unique_21,
                "n_feat_dup_21": n_feat_dup_21,
                "n_conflict_profiles_21": n_conflict_profiles,
                "n_conflict_rows_21": n_conflict_rows,
                "n_test": int(len(te_idx)),
                "test_overlap_count": int(te_in_tr.sum()),
                "test_overlap_pct": float(100.0 * te_in_tr.mean()),
                "pos_test_count": int(pos_mask.sum()),
                "pos_overlap_count": int(te_in_tr[pos_mask].sum()),
                "pos_overlap_pct": float(100.0 * te_in_tr[pos_mask].mean()),
                "neg_test_count": int(neg_mask.sum()),
                "neg_overlap_count": int(te_in_tr[neg_mask].sum()),
                "neg_overlap_pct": float(100.0 * te_in_tr[neg_mask].mean()),
            }
        )
    return pd.DataFrame(rows)


def _fit_eval_four_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    seed: int,
    protocol: str,
    device,
    max_indegree: int = 3,
    ess: float = 10.0,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    meta_cols = {
        "protocol": protocol,
        "seed": int(seed),
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "pos_rate_train": float(y_train.mean()),
        "pos_rate_test": float(y_test.mean()),
    }

    # --- Discrete path: CategoricalNB & BayesianNetwork ---
    disc = ClinicalDiscretizer().fit(X_train)
    X_tr_d = disc.transform(X_train)
    X_va_d = disc.transform(X_val)
    X_te_d = disc.transform(X_test)

    t0 = time.perf_counter()
    catnb = CategoricalNB(alpha=1.0, min_categories=disc.min_categories_)
    catnb.fit(X_tr_d, y_train)
    nb_train_sec = time.perf_counter() - t0
    nb_val_p = catnb.predict_proba(X_va_d)[:, 1]
    t1 = time.perf_counter()
    nb_te_p = catnb.predict_proba(X_te_d)[:, 1]
    nb_infer_sec = time.perf_counter() - t1
    tau_nb, _ = tune_threshold_macro_f1(y_val, nb_val_p)
    for mode, thr in (("default_0.50", 0.50), ("val_tuned_f1", tau_nb)):
        rows.append(
            {
                **meta_cols,
                "model": "CategoricalNB",
                "threshold_mode": mode,
                **evaluate_predictions(y_test, nb_te_p, threshold=thr, n_bins=ECE_N_BINS),
                "train_time_sec": nb_train_sec,
                "infer_time_sec": nb_infer_sec,
            }
        )

    X_tr_df = pd.DataFrame(X_tr_d, columns=list(ALL_FEATURES))
    X_va_df = pd.DataFrame(X_va_d, columns=list(ALL_FEATURES))
    X_te_df = pd.DataFrame(X_te_d, columns=list(ALL_FEATURES))
    train_bn = X_tr_df.copy()
    train_bn[TARGET_BINARY] = y_train
    state_names: dict[str, list[int]] = {
        col: list(range(int(k))) for col, k in zip(ALL_FEATURES, disc.min_categories_)
    }
    state_names[TARGET_BINARY] = [0, 1]

    t0 = time.perf_counter()
    scorer = BICScoreClass(train_bn, state_names=state_names)
    if _USE_PGMPY_V1_API:
        hc = NewHillClimbSearch(
            scoring_method=scorer,
            max_indegree=max_indegree,
            return_type="dag",
            show_progress=False,
        )
        hc.fit(train_bn)
        dag_edges = list(hc.causal_graph_.edges())
    else:  # pragma: no cover
        hc = HillClimbSearch(train_bn)
        dag = hc.estimate(scoring_method=scorer, max_indegree=max_indegree, show_progress=False)
        dag_edges = list(dag.edges())

    bn_model = BNModelClass(dag_edges)
    bn_model.add_nodes_from(list(train_bn.columns))
    if _USE_PGMPY_V1_API:
        estimator = DiscreteBayesianEstimator(
            state_names=state_names,
            prior_type="BDeu",
            equivalent_sample_size=ess,
        )
        bn_model.fit(train_bn, estimator=estimator)
    else:  # pragma: no cover
        estimator = BayesianEstimator(bn_model, train_bn, state_names=state_names)
        cpds = estimator.get_parameters(prior_type="BDeu", equivalent_sample_size=ess)
        bn_model.add_cpds(*cpds)
    bn_model.check_model()
    bn_train_sec = time.perf_counter() - t0

    bn_val_p = predict_proba_bn_exact(bn_model, X_va_df, target_col=TARGET_BINARY)
    t1 = time.perf_counter()
    bn_te_p = predict_proba_bn_exact(bn_model, X_te_df, target_col=TARGET_BINARY)
    bn_infer_sec = time.perf_counter() - t1
    tau_bn, _ = tune_threshold_macro_f1(y_val, bn_val_p)
    for mode, thr in (("default_0.50", 0.50), ("val_tuned_f1", tau_bn)):
        rows.append(
            {
                **meta_cols,
                "model": "BayesianNetwork",
                "threshold_mode": mode,
                **evaluate_predictions(y_test, bn_te_p, threshold=thr, n_bins=ECE_N_BINS),
                "train_time_sec": bn_train_sec,
                "infer_time_sec": bn_infer_sec,
            }
        )

    # --- Continuous path: LogisticRegression & MLP + Temp. Scaling ---
    scaler = build_continuous_scaler().fit(X_train.to_numpy(dtype=float))
    X_tr_s = scaler.transform(X_train.to_numpy(dtype=float))
    X_va_s = scaler.transform(X_val.to_numpy(dtype=float))
    X_te_s = scaler.transform(X_test.to_numpy(dtype=float))

    t0 = time.perf_counter()
    lr = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs", class_weight=None, random_state=seed)
    lr.fit(X_tr_s, y_train)
    lr_train_sec = time.perf_counter() - t0
    lr_val_p = lr.predict_proba(X_va_s)[:, 1]
    t1 = time.perf_counter()
    lr_te_p = lr.predict_proba(X_te_s)[:, 1]
    lr_infer_sec = time.perf_counter() - t1
    tau_lr, _ = tune_threshold_macro_f1(y_val, lr_val_p)
    for mode, thr in (("default_0.50", 0.50), ("val_tuned_f1", tau_lr)):
        rows.append(
            {
                **meta_cols,
                "model": "LogisticRegression",
                "threshold_mode": mode,
                **evaluate_predictions(y_test, lr_te_p, threshold=thr, n_bins=ECE_N_BINS),
                "train_time_sec": lr_train_sec,
                "infer_time_sec": lr_infer_sec,
            }
        )

    mlp, mlp_train_sec, _, _, _ = train_single_mlp(
        X_train_std=X_tr_s,
        y_train=y_train,
        X_val_std=X_va_s,
        y_val=y_val,
        seed=seed,
        device=device,
        pos_weight=None,
    )
    val_logits = predict_logits(mlp, X_va_s, device=device)
    t1 = time.perf_counter()
    te_logits = predict_logits(mlp, X_te_s, device=device)
    mlp_infer_sec = time.perf_counter() - t1
    temp_t, _, _ = fit_temperature_scaling(val_logits, y_val)
    mlp_val_p = sigmoid_np(val_logits / temp_t)
    mlp_te_p = sigmoid_np(te_logits / temp_t)
    tau_mlp, _ = tune_threshold_macro_f1(y_val, mlp_val_p)
    for mode, thr in (("default_0.50", 0.50), ("val_tuned_f1", tau_mlp)):
        rows.append(
            {
                **meta_cols,
                "model": "MLP + Temp. Scaling",
                "threshold_mode": mode,
                **evaluate_predictions(y_test, mlp_te_p, threshold=thr, n_bins=ECE_N_BINS),
                "train_time_sec": mlp_train_sec,
                "infer_time_sec": mlp_infer_sec,
            }
        )

    return rows


def run_sensitivity_experiments(
    csv_path: Path = DATASET_PATH,
    out_dir: Path = COMPARISON_OUTPUT_DIR,
    seeds: tuple[int, ...] = SEEDS,
    prefer_cuda: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run profile-overlap audit plus 5-seed group-by-profile and deduplicated experiments."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _select_device(prefer_cuda=prefer_cuda)
    print(f"[sensitivity] Using device: {device}", flush=True)

    X, y_binary, y_raw = load_dataset(csv_path)
    y_all = y_binary.to_numpy(dtype=np.int64)
    y_r = y_raw.to_numpy(dtype=np.int64)

    overlap_df = measure_profile_overlap(X, y_all, y_r, seeds=seeds)
    overlap_df.to_csv(out_dir / "sensitivity_profile_overlap.csv", index=False)
    print(
        f"[sensitivity] Mean Train-Test 21-feature profile overlap (original splits): "
        f"{overlap_df['test_overlap_pct'].mean():.2f}% "
        f"(pos: {overlap_df['pos_overlap_pct'].mean():.2f}%, "
        f"neg: {overlap_df['neg_overlap_pct'].mean():.2f}%)",
        flush=True,
    )

    # Deduplicated dataset (drop exact 22-column duplicates)
    dedup_full = X.copy()
    dedup_full["_y_raw"] = y_r
    dedup_full = dedup_full.drop_duplicates(keep="first").reset_index(drop=True)
    X_dedup = dedup_full.loc[:, list(ALL_FEATURES)].copy()
    y_dedup = (dedup_full["_y_raw"].to_numpy(dtype=np.int64) > 0).astype(np.int64)

    all_rows: list[dict[str, object]] = []
    for protocol in ("group_by_profile", "deduplicated"):
        X_cur = X if protocol == "group_by_profile" else X_dedup
        y_cur = y_all if protocol == "group_by_profile" else y_dedup
        for seed in seeds:
            t_s = time.perf_counter()
            if protocol == "group_by_profile":
                tr_idx, va_idx, te_idx = make_group_by_profile_splits(
                    X_cur, y_cur, seed=seed, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO
                )
            else:
                tr_idx, va_idx, te_idx = make_stratified_splits(
                    X_cur, y_cur, seed=seed, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, test_ratio=TEST_RATIO
                )
            rows = _fit_eval_four_models(
                X_cur.iloc[tr_idx], y_cur[tr_idx],
                X_cur.iloc[va_idx], y_cur[va_idx],
                X_cur.iloc[te_idx], y_cur[te_idx],
                seed=seed,
                protocol=protocol,
                device=device,
            )
            all_rows.extend(rows)
            print(
                f"[sensitivity] {protocol} seed={seed} done in {time.perf_counter() - t_s:.1f}s "
                f"(train={len(tr_idx)}, test={len(te_idx)}, pos_test={100*y_cur[te_idx].mean():.2f}%)",
                flush=True,
            )

    per_seed_df = pd.DataFrame(all_rows)
    per_seed_df.to_csv(out_dir / "sensitivity_per_seed.csv", index=False)

    summary_df = summarize_results(per_seed_df, group_cols=("protocol", "model", "threshold_mode"))
    # Attach mean split sizes and positive rates for transparency
    meta_agg = (
        per_seed_df.groupby(["protocol", "model", "threshold_mode"], sort=False)[
            ["n_train", "n_test", "pos_rate_train", "pos_rate_test"]
        ]
        .mean()
        .reset_index()
        .rename(
            columns={
                "n_train": "n_train_mean",
                "n_test": "n_test_mean",
                "pos_rate_train": "pos_rate_train_mean",
                "pos_rate_test": "pos_rate_test_mean",
            }
        )
    )
    summary_df = summary_df.merge(meta_agg, on=["protocol", "model", "threshold_mode"], how="left")
    summary_df.to_csv(out_dir / "sensitivity_summary.csv", index=False)

    return overlap_df, per_seed_df, summary_df
