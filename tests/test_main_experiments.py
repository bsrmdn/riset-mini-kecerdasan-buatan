"""Unit tests for Bayesian Network exact MB inference, MLP, Temperature Scaling, and stats."""

import numpy as np
import pandas as pd
import pytest
import torch
from pgmpy.estimators import BayesianEstimator
from pgmpy.inference import VariableElimination
from sklearn.metrics import average_precision_score, roc_auc_score

try:
    from pgmpy.models import DiscreteBayesianNetwork as BNModelClass
except ImportError:
    from pgmpy.models import BayesianNetwork as BNModelClass

from diabetes_risk.bayesian_network import extract_markov_blanket, predict_proba_bn_exact
from diabetes_risk.comparison import (
    evaluate_screening_thresholds,
    holm_bonferroni,
    paired_statistical_comparison,
    tost_equivalence_paired,
)
from diabetes_risk.mlp import (
    TabularMLP,
    fit_temperature_scaling,
    sigmoid_np,
)
from diabetes_risk.sensitivity import make_group_by_profile_splits


def _build_synthetic_bn() -> tuple[BNModelClass, pd.DataFrame]:
    """Build a 6-node BN including parents, child, collider spouse, and outside node."""
    rng = np.random.default_rng(123)
    n = 1500
    a = rng.integers(0, 2, size=n)
    b = rng.integers(0, 3, size=n)
    p_y = 1.0 / (1.0 + np.exp(-(-1.0 + 1.2 * a + 0.5 * (b - 1))))
    y = rng.binomial(1, p_y)
    s = rng.integers(0, 2, size=n)  # spouse via collider C
    p_c = 1.0 / (1.0 + np.exp(-(-0.8 + 1.5 * y + 1.0 * s)))
    c = rng.binomial(1, p_c)
    z = rng.integers(0, 2, size=n)  # outside Markov Blanket (linked only to A)
    p_z = np.where(a == 1, 0.7, 0.3)
    z = rng.binomial(1, p_z)

    df = pd.DataFrame({"A": a, "B": b, "S": s, "C": c, "Z": z, "Y": y})
    edges = [("A", "Y"), ("B", "Y"), ("Y", "C"), ("S", "C"), ("Z", "A")]
    state_names = {"A": [0, 1], "B": [0, 1, 2], "S": [0, 1], "C": [0, 1], "Z": [0, 1], "Y": [0, 1]}

    model = BNModelClass(edges)
    model.add_nodes_from(list(df.columns))
    cpds = BayesianEstimator(model, df, state_names=state_names).get_parameters(
        prior_type="BDeu",
        equivalent_sample_size=10,
    )
    model.add_cpds(*cpds)
    model.check_model()
    return model, df


def test_bn_exact_inference_matches_variable_elimination() -> None:
    model, df = _build_synthetic_bn()
    X_sample = df.drop(columns=["Y"]).iloc[:30].reset_index(drop=True)

    probs_fast = predict_proba_bn_exact(model, X_sample, target_col="Y")
    ve = VariableElimination(model)
    probs_ve = np.empty(len(X_sample), dtype=np.float64)
    for i, row in X_sample.iterrows():
        ev = {col: int(row[col]) for col in X_sample.columns}
        q = ve.query(variables=["Y"], evidence=ev, show_progress=False)
        pos_idx = list(q.state_names["Y"]).index(1)
        probs_ve[i] = float(q.values[pos_idx])

    assert np.allclose(probs_fast, probs_ve, atol=1e-10)


def test_bn_extract_markov_blanket_includes_collider_spouse() -> None:
    model, _ = _build_synthetic_bn()
    info = extract_markov_blanket(model, target_col="Y")
    assert info["parents"] == ["A", "B"]
    assert info["children"] == ["C"]
    assert info["spouses"] == ["S"]
    assert info["markov_blanket"] == ["A", "B", "C", "S"]
    assert "Z" not in info["markov_blanket"]
    assert info["n_edges"] == 5


def test_tabular_mlp_shape_and_determinism() -> None:
    x = torch.randn(16, 21)
    torch.manual_seed(7)
    m1 = TabularMLP(in_features=21)
    m1.eval()
    o1 = m1(x).detach().numpy()

    torch.manual_seed(7)
    m2 = TabularMLP(in_features=21)
    m2.eval()
    o2 = m2(x).detach().numpy()

    assert o1.shape == (16,)
    assert np.array_equal(o1, o2)


def test_temperature_scaling_reduces_nll_and_preserves_ranking() -> None:
    rng = np.random.default_rng(42)
    true_logits = rng.normal(loc=-0.5, scale=1.2, size=5000)
    y = rng.binomial(1, sigmoid_np(true_logits))
    # Artificially overconfident logits (scaled by 3.0)
    overconf_logits = true_logits * 3.0

    temp_t, nll_before, nll_after = fit_temperature_scaling(overconf_logits, y)
    assert temp_t > 2.0  # Should recover T ≈ 3.0
    assert nll_after < nll_before

    p_before = sigmoid_np(overconf_logits)
    p_after = sigmoid_np(overconf_logits / temp_t)
    assert roc_auc_score(y, p_before) == pytest.approx(roc_auc_score(y, p_after), abs=1e-12)
    assert average_precision_score(y, p_before) == pytest.approx(average_precision_score(y, p_after), abs=1e-12)


def test_paired_statistical_comparison_values() -> None:
    seeds = [1, 2, 3, 4, 5]
    a_vals = np.array([0.70, 0.72, 0.71, 0.73, 0.74])
    b_vals = np.array([0.65, 0.66, 0.66, 0.67, 0.68])
    rows = []
    for s, va, vb in zip(seeds, a_vals, b_vals):
        rows.append({"seed": s, "model": "ModelA", "threshold_mode": "val_tuned_f1", "macro_f1": va})
        rows.append({"seed": s, "model": "ModelB", "threshold_mode": "val_tuned_f1", "macro_f1": vb})
    df = pd.DataFrame(rows)
    res = paired_statistical_comparison(
        df,
        comparisons=(("ModelA", "ModelB"),),
        metrics=(("macro_f1", "val_tuned_f1"),),
    )
    assert len(res) == 1
    expected_delta = float((a_vals - b_vals).mean())
    assert res["delta_a_minus_b"].iloc[0] == pytest.approx(expected_delta)
    assert res["t_pvalue"].iloc[0] < 0.001
    assert res["sig_p05"].iloc[0]
    assert res["cohens_dz"].iloc[0] > 5.0


def test_holm_bonferroni_and_tost_equivalence() -> None:
    raw = np.array([0.04, 0.01, 0.03, 0.20])
    adj = holm_bonferroni(raw)
    # Expected sorted order: 0.01*4=0.04, 0.03*3=0.09, 0.04*2=0.09 (monotone max), 0.20*1=0.20
    expected = np.array([0.09, 0.04, 0.09, 0.20])
    assert np.allclose(adj, expected, atol=1e-12)
    assert np.all((adj >= 0.0) & (adj <= 1.0))

    diff_equiv = np.array([-0.001, 0.0005, -0.0008, 0.0012, -0.0002])
    p_tost, lo90, hi90 = tost_equivalence_paired(diff_equiv, margin=0.005)
    assert p_tost < 0.01
    assert lo90 > -0.005 and hi90 < 0.005

    diff_large = np.array([0.010, 0.012, 0.009, 0.011, 0.010])
    p_tost_large, _, _ = tost_equivalence_paired(diff_large, margin=0.005)
    assert p_tost_large > 0.50


def test_group_by_profile_splits_zero_overlap() -> None:
    rng = np.random.default_rng(7)
    base_profiles = rng.integers(0, 3, size=(120, 4))
    # Repeat profiles so naive splitting would leak identical profiles across partitions.
    repeated = np.repeat(base_profiles, repeats=3, axis=0)
    X = pd.DataFrame(repeated, columns=["F1", "F2", "F3", "F4"])
    y = rng.binomial(1, 0.25, size=len(X))

    tr, va, te = make_group_by_profile_splits(X, y, seed=42)
    assert len(tr) + len(va) + len(te) == len(X)
    g_tr = set(map(tuple, X.iloc[tr].to_numpy()))
    g_va = set(map(tuple, X.iloc[va].to_numpy()))
    g_te = set(map(tuple, X.iloc[te].to_numpy()))
    assert g_tr.isdisjoint(g_va)
    assert g_tr.isdisjoint(g_te)
    assert g_va.isdisjoint(g_te)


def test_screening_thresholds_monotonic_recall() -> None:
    rng = np.random.default_rng(99)
    y = rng.binomial(1, 0.2, size=2000)
    probs = np.clip(0.15 + 0.5 * y + rng.normal(0, 0.2, size=2000), 0.01, 0.99)
    probs_map = {
        "CategoricalNB": probs,
        "LogisticRegression": probs,
        "BayesianNetwork": probs,
        "MLP + Temp. Scaling": probs,
    }
    tuned = {m: 0.30 for m in probs_map}
    df = evaluate_screening_thresholds(y, probs_map, tuned_thresholds=tuned)
    sub = df[df["model"] == "MLP + Temp. Scaling"].sort_values("threshold")
    recalls = sub["sensitivity"].to_numpy()
    specs = sub["specificity"].to_numpy()
    assert np.all(np.diff(recalls) <= 1e-12)
    assert np.all(np.diff(specs) >= -1e-12)
