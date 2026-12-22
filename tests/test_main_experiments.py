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
from diabetes_risk.comparison import paired_statistical_comparison
from diabetes_risk.mlp import (
    TabularMLP,
    fit_temperature_scaling,
    sigmoid_np,
)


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
