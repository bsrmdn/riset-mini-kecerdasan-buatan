"""Bayesian Network (pgmpy) structure/parameter learning, exact MB inference, and DAG plots."""

import json
import os
import platform
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import pgmpy
import seaborn as sns
from matplotlib.patches import Patch

try:
    from pgmpy.causal_discovery import HillClimbSearch as NewHillClimbSearch
    from pgmpy.models import DiscreteBayesianNetwork as BNModelClass
    from pgmpy.parameter_estimator import DiscreteBayesianEstimator
    from pgmpy.structure_score import BIC as BICScoreClass

    _USE_PGMPY_V1_API = True
except ImportError:  # pragma: no cover - fallback for older pgmpy 0.1.x
    from pgmpy.estimators import BayesianEstimator, HillClimbSearch
    from pgmpy.estimators import BicScore as BICScoreClass
    from pgmpy.models import BayesianNetwork as BNModelClass

    _USE_PGMPY_V1_API = False

from .baselines import ERROR_PROFILE_FEATURES
from .config import (
    ALL_FEATURES,
    BN_OUTPUT_DIR,
    DATASET_PATH,
    ECE_N_BINS,
    FIGURES_DIR,
    SEEDS,
    TARGET_BINARY,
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
from .preprocessing import ClinicalDiscretizer

sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)


def _stable_sigmoid(diff: np.ndarray) -> np.ndarray:
    z = np.asarray(diff, dtype=np.float64)
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def _encode_column_indices(values: np.ndarray, state_list: list[object]) -> np.ndarray:
    """Map observed column values to integer indices matching CPD state_names order."""
    # Fast path when states are contiguous ints [0, 1, ..., K-1]
    if state_list == list(range(len(state_list))):
        return values.astype(np.int64, copy=False)
    mapping = {s: i for i, s in enumerate(state_list)}
    return np.asarray([mapping[v] for v in values], dtype=np.int64)


def predict_proba_bn_exact(
    model: BNModelClass,
    X_disc_df: pd.DataFrame,
    target_col: str = TARGET_BINARY,
) -> np.ndarray:
    """Exact vectorized Markov-blanket posterior inference P(Y=1 | x).

    Uses the Bayesian Network Markov Blanket factorization:
        P(Y=y | x) ∝ P(Y=y | Pa(Y)=x_Pa(Y)) * ∏_{C ∈ Ch(Y)} P(C=x_C | Pa(C)=x_Pa(C)|_{Y=y})

    Mathematically identical to Variable Elimination when all non-target nodes
    are observed, while running in milliseconds on 38,000+ rows.
    """
    n_rows = len(X_disc_df)
    if n_rows == 0:
        return np.array([], dtype=np.float64)

    cpd_y = model.get_cpds(target_col)
    y_states = list(cpd_y.state_names[target_col])
    if 0 not in y_states or 1 not in y_states:
        raise ValueError(f"Target CPD must contain states 0 and 1, got {y_states}.")
    y_pos_idx = y_states.index(1)
    y_neg_idx = y_states.index(0)

    col_cache: dict[str, np.ndarray] = {
        col: X_disc_df[col].to_numpy()
        for col in X_disc_df.columns
        if col != target_col
    }

    log_joint = {0: np.zeros(n_rows, dtype=np.float64), 1: np.zeros(n_rows, dtype=np.float64)}
    eps = 1e-300

    # Term 1: P(Y = y | Pa(Y))
    vals_y = cpd_y.values
    ev_vars_y = list(cpd_y.variables[1:])
    ev_idx_y = [
        _encode_column_indices(col_cache[v], list(cpd_y.state_names[v]))
        for v in ev_vars_y
    ]
    for y_val, y_idx in ((0, y_neg_idx), (1, y_pos_idx)):
        if ev_idx_y:
            probs = vals_y[tuple([y_idx] + ev_idx_y)]
        else:
            probs = np.full(n_rows, float(vals_y[y_idx]), dtype=np.float64)
        log_joint[y_val] += np.log(np.clip(probs, eps, 1.0))

    # Term 2: ∏_{C ∈ Ch(Y)} P(C = x_C | Pa(C) with Y set to y)
    children = sorted(model.get_children(target_col))
    for child in children:
        cpd_c = model.get_cpds(child)
        vals_c = cpd_c.values
        c_vars = list(cpd_c.variables)
        for y_val, y_idx in ((0, y_neg_idx), (1, y_pos_idx)):
            idx_tuple = []
            for v in c_vars:
                if v == target_col:
                    idx_tuple.append(np.full(n_rows, y_idx, dtype=np.int64))
                else:
                    idx_tuple.append(
                        _encode_column_indices(col_cache[v], list(cpd_c.state_names[v]))
                    )
            probs_c = vals_c[tuple(idx_tuple)]
            log_joint[y_val] += np.log(np.clip(probs_c, eps, 1.0))

    return _stable_sigmoid(log_joint[1] - log_joint[0])


def count_bn_parameters(model: BNModelClass) -> int:
    """Count total independent scalar parameters across all CPDs in the BN."""
    total = 0
    for cpd in model.get_cpds():
        card_var = int(cpd.variable_card)
        parent_prod = int(np.prod(cpd.cardinality[1:])) if len(cpd.cardinality) > 1 else 1
        total += (card_var - 1) * parent_prod
    return total


def extract_markov_blanket(
    model: BNModelClass,
    target_col: str = TARGET_BINARY,
) -> dict[str, object]:
    """Extract target parents, children, spouses, full Markov Blanket, and DAG stats."""
    parents = sorted(model.get_parents(target_col))
    children = sorted(model.get_children(target_col))
    spouses_set: set[str] = set()
    for ch in children:
        for p in model.get_parents(ch):
            if p != target_col:
                spouses_set.add(p)
    spouses = sorted(spouses_set - set(parents) - set(children))
    mb = sorted(set(parents) | set(children) | spouses_set)
    edges = sorted([str(u), str(v)] for u, v in model.edges())

    return {
        "parents": parents,
        "children": children,
        "spouses": spouses,
        "markov_blanket": mb,
        "n_edges": len(edges),
        "n_parameters": count_bn_parameters(model),
        "edges": edges,
    }


def _short_label(name: str) -> str:
    return {
        "Diabetes_binary": "Diabetes\n(Target)",
        "HeartDiseaseorAttack": "HeartDisease\norAttack",
        "HvyAlcoholConsump": "HvyAlcohol\nConsump",
        "AnyHealthcare": "AnyHealth\ncare",
        "NoDocbcCost": "NoDocbc\nCost",
        "PhysActivity": "Phys\nActivity",
    }.get(name, name)


def plot_bn_dag_and_markov_blanket(
    edge_df: pd.DataFrame,
    mb_df: pd.DataFrame,
    n_seeds: int,
    out_path: Path,
    min_edge_count: int = 3,
) -> None:
    """Plot consensus BN DAG (edges >=3/5 seeds) and Markov Blanket stability."""
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 7.6), dpi=300, gridspec_kw={"width_ratios": [1.55, 0.95]})

    # --- Panel A: Consensus DAG with concentric role-based layout ---
    ax = axes[0]
    cons_edges = edge_df[edge_df["count"] >= min_edge_count]
    G = nx.DiGraph()
    G.add_node(TARGET_BINARY)
    for f in ALL_FEATURES:
        G.add_node(f)
    for _, row in cons_edges.iterrows():
        G.add_edge(row["source"], row["target"], count=int(row["count"]))

    role_map = {}
    for _, row in mb_df.iterrows():
        if row["mb_count"] >= min_edge_count:
            role_map[row["feature"]] = row["dominant_role"]

    parents_cons = sorted([f for f, r in role_map.items() if r == "Parent"])
    children_cons = sorted([f for f, r in role_map.items() if r == "Child"])
    spouses_cons = sorted([f for f, r in role_map.items() if r == "Spouse"])
    others_cons = sorted([f for f in ALL_FEATURES if f not in role_map])

    def _ring_positions(nodes: list[str], rx: float, ry: float, phase: float = 0.0) -> dict[str, tuple[float, float]]:
        pos_d: dict[str, tuple[float, float]] = {}
        k = len(nodes)
        for i, node in enumerate(nodes):
            ang = phase + 2.0 * np.pi * i / max(k, 1)
            pos_d[node] = (rx * np.cos(ang), ry * np.sin(ang))
        return pos_d

    pos: dict[str, tuple[float, float]] = {TARGET_BINARY: (0.0, 0.0)}
    # Inner ring: Parents on left half, Children on right half for clear causal reading
    if parents_cons:
        for i, node in enumerate(parents_cons):
            ang = np.pi + (i - (len(parents_cons) - 1) / 2.0) * (0.95 * np.pi / max(len(parents_cons), 1))
            pos[node] = (1.85 * np.cos(ang), 1.55 * np.sin(ang))
    if children_cons:
        for i, node in enumerate(children_cons):
            ang = (i - (len(children_cons) - 1) / 2.0) * (0.95 * np.pi / max(len(children_cons), 1))
            pos[node] = (1.85 * np.cos(ang), 1.55 * np.sin(ang))
    pos.update(_ring_positions(spouses_cons, rx=3.15, ry=2.65, phase=0.28))
    pos.update(_ring_positions(others_cons, rx=4.45, ry=3.55, phase=0.12))

    # Draw edges first
    for u, v, data in G.edges(data=True):
        cnt = int(data["count"])
        lw = 0.9 + 0.45 * (cnt - min_edge_count + 1)
        alpha = 0.45 + 0.16 * (cnt - min_edge_count + 1)
        is_target_edge = (u == TARGET_BINARY or v == TARGET_BINARY)
        ecolor = "#C44E52" if is_target_edge else "#666666"
        ax.annotate(
            "",
            xy=pos[v],
            xytext=pos[u],
            arrowprops={
                "arrowstyle": "-|>",
                "color": ecolor,
                "lw": lw,
                "alpha": min(alpha, 0.95),
                "shrinkA": 19,
                "shrinkB": 19,
                "mutation_scale": 10 if is_target_edge else 8,
                "connectionstyle": "arc3,rad=0.06",
            },
            zorder=1,
        )

    role_colors = {
        "Target": "#C44E52",
        "Parent": "#0072B2",
        "Child": "#D55E00",
        "Spouse": "#E69F00",
        "Outside MB": "#D9DEE4",
    }

    for node, (x, y) in pos.items():
        if node == TARGET_BINARY:
            role = "Target"
            txt_color = "white"
            fsize = 8.0
            fweight = "bold"
            edge_c = "#7A1C1F"
        else:
            role = role_map.get(node, "Outside MB")
            txt_color = "white" if role in ("Parent", "Child") else "#1E1E1E"
            fsize = 7.0 if role != "Outside MB" else 6.4
            fweight = "bold" if role != "Outside MB" else "normal"
            edge_c = "#222222" if role != "Outside MB" else "#777777"

        ax.text(
            x,
            y,
            _short_label(node),
            ha="center",
            va="center",
            fontsize=fsize,
            fontweight=fweight,
            color=txt_color,
            zorder=3,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": role_colors[role],
                "edgecolor": edge_c,
                "linewidth": 1.0 if role != "Outside MB" else 0.7,
            },
        )

    ax.set_xlim(-5.2, 5.2)
    ax.set_ylim(-4.15, 4.15)
    ax.axis("off")
    ax.set_title(
        f"A. DAG Konsensus Bayesian Network (Edge Muncul ≥ {min_edge_count}/{n_seeds} Seed)",
        fontweight="bold",
        fontsize=10.5,
        pad=10,
    )
    legend_handles = [
        Patch(facecolor=role_colors["Target"], edgecolor="#7A1C1F", label="Target (Diabetes_binary)"),
        Patch(facecolor=role_colors["Parent"], edgecolor="#222222", label="Parent Target"),
        Patch(facecolor=role_colors["Child"], edgecolor="#222222", label="Child Target"),
        Patch(facecolor=role_colors["Spouse"], edgecolor="#222222", label="Spouse Target"),
        Patch(facecolor=role_colors["Outside MB"], edgecolor="#777777", label="Di luar Markov Blanket"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=3,
        fontsize=7.8,
        frameon=True,
        bbox_to_anchor=(0.5, -0.02),
    )

    # --- Panel B: Markov Blanket stability bar chart ---
    ax_b = axes[1]
    mb_plot = mb_df[mb_df["mb_count"] > 0].sort_values(["mb_count", "feature"], ascending=[True, False])
    y_pos = np.arange(len(mb_plot))
    bar_colors = [role_colors.get(r, "#888888") for r in mb_plot["dominant_role"]]
    bars = ax_b.barh(y_pos, mb_plot["mb_count"], color=bar_colors, edgecolor="#222222", linewidth=0.5)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(mb_plot["feature"], fontsize=8.3)
    ax_b.set_xlim(0, n_seeds + 1.1)
    ax_b.set_xticks(range(0, n_seeds + 1))
    ax_b.set_xlabel(f"Frekuensi dalam Markov Blanket (dari {n_seeds} Seed)")
    ax_b.set_title("B. Stabilitas Anggota Markov Blanket Target", fontweight="bold", fontsize=10.5, pad=10)
    for bar, (_, row) in zip(bars, mb_plot.iterrows()):
        ax_b.text(
            float(row["mb_count"]) + 0.1,
            bar.get_y() + bar.get_height() / 2,
            f"{int(row['mb_count'])}/{n_seeds} ({row['dominant_role']})",
            va="center",
            fontsize=7.3,
        )
    sns.despine(ax=ax_b)

    fig.suptitle(
        "Interpretabilitas Struktural Bayesian Network (Hill-Climb + BIC, max_indegree = 3, BDeu ess = 10)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_bayesian_network(
    csv_path: Path = DATASET_PATH,
    out_dir: Path = BN_OUTPUT_DIR,
    figures_dir: Path = FIGURES_DIR,
    seeds: tuple[int, ...] = SEEDS,
    max_indegree: int = 3,
    ess: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run 5-seed Bayesian Network (Hill-Climb + BIC, BDeu) with exact MB inference."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X, y_binary, _ = load_dataset(csv_path)
    y_all = y_binary.to_numpy(dtype=np.int64)

    per_seed_rows: list[dict[str, object]] = []
    fn_rows: list[dict[str, object]] = []
    struct_records: list[dict[str, object]] = []
    edge_counter: Counter[tuple[str, str]] = Counter()
    role_counts: dict[str, Counter[str]] = {f: Counter() for f in ALL_FEATURES}
    y_test_seed42: np.ndarray | None = None
    bn_probs_seed42: np.ndarray | None = None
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

        # Fit ClinicalDiscretizer strictly on Train (identical to CategoricalNB)
        discretizer = ClinicalDiscretizer().fit(X_train)
        X_tr_disc = pd.DataFrame(discretizer.transform(X_train), columns=list(ALL_FEATURES))
        X_va_disc = pd.DataFrame(discretizer.transform(X_val), columns=list(ALL_FEATURES))
        X_te_disc = pd.DataFrame(discretizer.transform(X_test), columns=list(ALL_FEATURES))

        train_df = X_tr_disc.copy()
        train_df[TARGET_BINARY] = y_train

        state_names: dict[str, list[int]] = {
            col: list(range(int(k)))
            for col, k in zip(ALL_FEATURES, discretizer.min_categories_)
        }
        state_names[TARGET_BINARY] = [0, 1]

        # Structure learning: Hill-Climb + BIC (max_indegree=3)
        t0 = time.perf_counter()
        scorer = BICScoreClass(train_df, state_names=state_names)
        if _USE_PGMPY_V1_API:
            hc = NewHillClimbSearch(
                scoring_method=scorer,
                max_indegree=max_indegree,
                return_type="dag",
                show_progress=False,
            )
            hc.fit(train_df)
            dag_edges = list(hc.causal_graph_.edges())
        else:  # pragma: no cover - fallback for older pgmpy 0.1.x
            hc = HillClimbSearch(train_df)
            dag = hc.estimate(
                scoring_method=scorer,
                max_indegree=max_indegree,
                show_progress=False,
            )
            dag_edges = list(dag.edges())
        structure_time = time.perf_counter() - t0

        # Parameter learning: Bayesian Estimator (BDeu)
        t1 = time.perf_counter()
        bn_model = BNModelClass(dag_edges)
        bn_model.add_nodes_from(list(train_df.columns))
        if _USE_PGMPY_V1_API:
            estimator = DiscreteBayesianEstimator(
                state_names=state_names,
                prior_type="BDeu",
                equivalent_sample_size=ess,
            )
            bn_model.fit(train_df, estimator=estimator)
        else:  # pragma: no cover - fallback for older pgmpy 0.1.x
            estimator = BayesianEstimator(bn_model, train_df, state_names=state_names)
            cpds = estimator.get_parameters(
                prior_type="BDeu",
                equivalent_sample_size=ess,
            )
            bn_model.add_cpds(*cpds)
        bn_model.check_model()
        param_time = time.perf_counter() - t1

        train_time = structure_time + param_time

        # Extract DAG and Markov Blanket metadata
        mb_info = extract_markov_blanket(bn_model, target_col=TARGET_BINARY)
        struct_records.append(
            {
                "seed": int(seed),
                "structure_time_sec": float(structure_time),
                "param_time_sec": float(param_time),
                **mb_info,
            }
        )
        for u, v in mb_info["edges"]:
            edge_counter[(u, v)] += 1
        for p in mb_info["parents"]:
            role_counts[p]["Parent"] += 1
        for ch in mb_info["children"]:
            role_counts[ch]["Child"] += 1
        for sp in mb_info["spouses"]:
            role_counts[sp]["Spouse"] += 1

        # Exact vectorized Markov Blanket inference
        val_prob = predict_proba_bn_exact(bn_model, X_va_disc, target_col=TARGET_BINARY)

        t2 = time.perf_counter()
        test_prob = predict_proba_bn_exact(bn_model, X_te_disc, target_col=TARGET_BINARY)
        infer_time = time.perf_counter() - t2

        if not (np.all(np.isfinite(val_prob)) and np.all(np.isfinite(test_prob))):
            raise RuntimeError(f"Non-finite BN probabilities at seed={seed}.")

        if seed == seeds[0]:
            y_test_seed42 = y_test.copy()
            bn_probs_seed42 = test_prob.copy()

        tau_star, val_best_f1 = tune_threshold_macro_f1(y_val, val_prob)
        for mode, thr in (("default_0.50", 0.50), ("val_tuned_f1", tau_star)):
            metrics = evaluate_predictions(y_test, test_prob, threshold=thr, n_bins=ECE_N_BINS)
            per_seed_rows.append(
                {
                    "seed": int(seed),
                    "model": "BayesianNetwork",
                    "threshold_mode": mode,
                    "val_macro_f1_at_tau": float(val_best_f1) if mode == "val_tuned_f1" else np.nan,
                    **metrics,
                    "train_time_sec": float(train_time),
                    "structure_time_sec": float(structure_time),
                    "param_time_sec": float(param_time),
                    "infer_time_sec": float(infer_time),
                    "n_edges": int(mb_info["n_edges"]),
                    "n_parameters": int(mb_info["n_parameters"]),
                    "mb_size": int(len(mb_info["markov_blanket"])),
                }
            )

            pred = (test_prob >= thr).astype(np.int64)
            fn_mask = (y_test == 1) & (pred == 0)
            tp_mask = (y_test == 1) & (pred == 1)
            if fn_mask.sum() > 0 and tp_mask.sum() > 0:
                profile: dict[str, object] = {
                    "seed": int(seed),
                    "model": "BayesianNetwork",
                    "threshold_mode": mode,
                    "threshold": float(thr),
                    "fn_count": int(fn_mask.sum()),
                    "tp_count": int(tp_mask.sum()),
                    "fn_rate_pct": float(fn_mask.sum() / (fn_mask.sum() + tp_mask.sum()) * 100.0),
                }
                for feat in ERROR_PROFILE_FEATURES:
                    vals = X_test[feat].to_numpy(dtype=float)
                    profile[f"fn_{feat}_mean"] = float(vals[fn_mask].mean())
                    profile[f"tp_{feat}_mean"] = float(vals[tp_mask].mean())
                fn_rows.append(profile)

        print(
            f"  [BN] Seed {seed}: edges={mb_info['n_edges']}, params={mb_info['n_parameters']}, "
            f"MB={len(mb_info['markov_blanket'])}, struct_t={structure_time:.2f}s, param_t={param_time:.2f}s."
        )

    per_seed_df = pd.DataFrame(per_seed_rows)
    per_seed_df.to_csv(out_dir / "per_seed_results.csv", index=False)

    summary_df = summarize_results(per_seed_df, group_cols=("model", "threshold_mode"))
    summary_df.to_csv(out_dir / "summary_results.csv", index=False)

    (out_dir / "bn_structure_per_seed.json").write_text(
        json.dumps(struct_records, indent=2),
        encoding="utf-8",
    )

    edge_rows = [
        {"source": u, "target": v, "count": int(cnt), "frequency": float(cnt / len(seeds))}
        for (u, v), cnt in sorted(edge_counter.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    ]
    edge_df = pd.DataFrame(edge_rows)
    edge_df.to_csv(out_dir / "dag_edges_stability.csv", index=False)

    mb_rows: list[dict[str, object]] = []
    for feat in ALL_FEATURES:
        rc = role_counts[feat]
        p_cnt = int(rc.get("Parent", 0))
        c_cnt = int(rc.get("Child", 0))
        s_cnt = int(rc.get("Spouse", 0))
        mb_cnt = p_cnt + c_cnt + s_cnt
        if mb_cnt == 0:
            dom = "Outside MB"
        else:
            dom = max((("Parent", p_cnt), ("Child", c_cnt), ("Spouse", s_cnt)), key=lambda kv: kv[1])[0]
        mb_rows.append(
            {
                "feature": feat,
                "parent_count": p_cnt,
                "child_count": c_cnt,
                "spouse_count": s_cnt,
                "mb_count": mb_cnt,
                "mb_frequency": float(mb_cnt / len(seeds)),
                "dominant_role": dom,
            }
        )
    mb_df = pd.DataFrame(mb_rows).sort_values(["mb_count", "parent_count", "child_count", "feature"], ascending=[False, False, False, True])
    mb_df.to_csv(out_dir / "markov_blanket_stability.csv", index=False)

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

    assert y_test_seed42 is not None and bn_probs_seed42 is not None
    np.savez_compressed(
        out_dir / "seed42_test_probs.npz",
        y_test=y_test_seed42,
        bayesian_network=bn_probs_seed42,
    )

    metadata = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "pgmpy_version": pgmpy.__version__,
        "networkx_version": nx.__version__,
        "structure_learning": "HillClimbSearch + BIC",
        "max_indegree": max_indegree,
        "parameter_learning": "BayesianEstimator (BDeu)",
        "equivalent_sample_size": ess,
        "inference": "Exact vectorized log-space Markov Blanket factorization",
        "seeds": list(seeds),
        "split_ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "split_sizes": split_sizes,
        "ece_n_bins": ECE_N_BINS,
    }
    (out_dir / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    plot_bn_dag_and_markov_blanket(
        edge_df=edge_df,
        mb_df=mb_df,
        n_seeds=len(seeds),
        out_path=figures_dir / "bn_dag_markov_blanket.png",
        min_edge_count=3,
    )

    return per_seed_df, summary_df, edge_df, mb_df
