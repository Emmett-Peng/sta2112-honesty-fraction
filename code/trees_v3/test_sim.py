#!/usr/bin/env python
"""
Deterministic verification of the simulation code (the proposal's "small
deterministic examples with analytically known answers").

    python test_sim.py          # plain run
    pytest -q test_sim.py       # also works
"""
from __future__ import annotations

import numpy as np
from scipy import stats

import config as cfg
import sim_lib as sl


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def brute_force_best_split(X, w, y, min_per_arm, min_frac):
    """Slow, obviously-correct reference: loop over every feature and every cut."""
    m = len(y)
    def tau(mask):
        a, b = (mask & (w == 1)), (mask & (w == 0))
        return y[a].mean() - y[b].mean(), a.sum(), b.sum()
    allm = np.ones(m, bool)
    tau_P, _, _ = tau(allm)
    best = None
    for j in range(X.shape[1]):
        xs = np.unique(X[:, j])
        for c in 0.5 * (xs[:-1] + xs[1:]):
            L, R = X[:, j] <= c, X[:, j] > c
            tL, n1L, n0L = tau(L)
            tR, n1R, n0R = tau(R)
            if min(n1L, n0L, n1R, n0R) < min_per_arm: continue
            if L.sum() < min_frac * m - 1e-9 or R.sum() < min_frac * m - 1e-9: continue
            g = (L.sum() * tL ** 2 + R.sum() * tR ** 2) / m - tau_P ** 2
            if best is None or g > best[0] + 1e-15:
                best = (g, j, c)
    return best


# --------------------------------------------------------------------------
# 1. split gain -- hand-computed example
# --------------------------------------------------------------------------
def test_split_gain_hand_example():
    X = (np.arange(1, 9) / 10.0).reshape(-1, 1)             # .1 ... .8
    W = np.array([1, 0, 1, 0, 1, 0, 1, 0], float)
    Y = np.array([5, 1, 5, 1, 3, 3, 3, 3], float)
    # parent tau = 4 - 2 = 2. Cut .45: left tau=4 (n=4), right tau=0 (n=4)
    # gain = (4*16 + 4*0)/8 - 2^2 = 4.  (hand-checked alternatives: .25->1.333, .35->2.278, .55->2.944)
    g, j, c = sl.best_split(X, W, Y, np.arange(8), min_per_arm=1, min_frac=0.0)
    assert j == 0 and abs(c - 0.45) < 1e-12 and abs(g - 4.0) < 1e-12, (g, j, c)


def test_vectorised_matches_brute_force():
    rng = np.random.default_rng(1)
    for trial in range(40):
        n = int(rng.integers(40, 200))
        X = rng.random((n, 3))
        W = rng.integers(0, 2, n).astype(float)
        Y = X[:, 0] + W * (X[:, 1] > 0.5) + rng.normal(size=n)
        for k, f in [(1, 0.0), (5, 0.10), (10, 0.10), (20, 0.20)]:
            ref = brute_force_best_split(X, W, Y, k, f)
            got = sl.best_split(X, W, Y, np.arange(n), k, f)
            if ref is None:
                assert got is None
            else:
                assert got is not None
                assert abs(ref[0] - got[0]) < 1e-9 and ref[1] == got[1] and abs(ref[2] - got[2]) < 1e-12


# --------------------------------------------------------------------------
# 2. exact leaf targets
# --------------------------------------------------------------------------
def test_leaf_targets():
    d = 1.5
    full = (np.zeros(2), np.ones(2))
    # root leaf: mean-zero effect, mass 1
    for eff in ("threshold", "interaction"):
        t, m = sl.leaf_target_and_mass(*full, eff, d)
        assert abs(t) < 1e-12 and abs(m - 1) < 1e-12
    # threshold: X1 > .5 -> +delta ; X1 <= .5 -> -delta ; straddling box -> mass-weighted
    t, m = sl.leaf_target_and_mass(np.array([.5, 0]), np.array([1, 1.]), "threshold", d)
    assert abs(t - d) < 1e-12 and abs(m - .5) < 1e-12
    t, m = sl.leaf_target_and_mass(np.array([0, 0]), np.array([.7, 1.]), "threshold", d)
    assert abs(t - d * (0.2 - 0.5) / 0.7) < 1e-12 and abs(m - .7) < 1e-12
    # interaction: g = u1(1+u2)/sqrt2 -> (+,+): sqrt2 ; (-,+): -sqrt2 ; u2=- : 0
    s2 = np.sqrt(2)
    t, _ = sl.leaf_target_and_mass(np.array([.5, .5]), np.array([1, 1.]), "interaction", d)
    assert abs(t - d * s2) < 1e-12
    t, _ = sl.leaf_target_and_mass(np.array([0, .5]), np.array([.5, 1.]), "interaction", d)
    assert abs(t + d * s2) < 1e-12
    t, _ = sl.leaf_target_and_mass(np.array([0, 0]), np.array([1, .5]), "interaction", d)
    assert abs(t) < 1e-12                                  # X2 low => tau = 0
    t, _ = sl.leaf_target_and_mass(np.array([.5, 0]), np.array([1, 1.]), "interaction", d)
    assert abs(t - d / s2) < 1e-12                         # E[tau | X1 high] = delta/sqrt2
    t, _ = sl.leaf_target_and_mass(np.array([0, .5]), np.array([1, 1.]), "interaction", d)
    assert abs(t) < 1e-12                                  # E[tau | X2 high] = 0
    # noise covariate cuts change the mass but not the target
    t, m = sl.leaf_target_and_mass(np.array([.5, 0, 0.0]), np.array([1, 1, .25]), "threshold", d)
    assert abs(t - d) < 1e-12 and abs(m - .5 * .25) < 1e-12
    # Monte Carlo cross-check of an awkward rectangle
    rng = np.random.default_rng(0)
    lo, hi = np.array([.2, .35]), np.array([.8, .9])
    Xm = rng.uniform(lo, hi, size=(2_000_000, 2))
    for eff in ("threshold", "interaction"):
        t, _ = sl.leaf_target_and_mass(lo, hi, eff, d)
        assert abs(t - sl.tau_fun(Xm, eff, d).mean()) < 2e-3


def test_dgp_moments():
    rng = np.random.default_rng(2)
    X = rng.random((1_000_000, 2))
    for eff in cfg.STEP_EFFECTS + cfg.CONTINUOUS_EFFECTS:
        g = sl.g_fun(X, eff)
        assert abs(g.mean()) < 3e-3 and abs(g.var() - 1) < 5e-3, eff  # mean 0, variance 1
    # SNR = Var(tau)/sigma^2 = delta^2/sigma^2
    assert abs(sl.tau_fun(X, "threshold", 1.5).var() / 4.0 - 1.5 ** 2 / 4.0) < 5e-3


def test_continuous_effects_standardised_exactly():
    # quadrature check (much tighter than Monte Carlo): E[g] = 0, E[g^2] = 1
    x, w = sl._gl_unit(300)
    G1, G2 = np.meshgrid(x, x, indexing="ij")
    P = np.column_stack([G1.ravel(), G2.ravel()]); W2 = np.outer(w, w).ravel()
    for eff in cfg.CONTINUOUS_EFFECTS:
        g = sl.g_fun(P, eff)
        assert abs(W2 @ g) < 1e-10 and abs(W2 @ g ** 2 - 1) < 1e-10, eff
    # smooth_step tends to the threshold effect as k grows (same sign everywhere off 0.5)
    pts = np.array([[.2, .5], [.45, .5], [.55, .5], [.9, .5]])
    assert np.array_equal(np.sign(sl.g_fun(pts, "smooth_step")), sl.g_fun(pts, "threshold"))


def test_continuous_leaf_targets():
    d = 1.5
    # root leaf: E[tau] = 0
    for eff in cfg.CONTINUOUS_EFFECTS:
        t, m = sl.leaf_target_and_mass(np.zeros(2), np.ones(2), eff, d)
        assert abs(t) < 1e-10 and abs(m - 1) < 1e-12, eff
    # linear: closed form  E[sqrt3 (2 X1 - 1) | a < X1 < b] = sqrt3 (a + b - 1)
    for a, b in [(0, .5), (.2, .9), (.6, .61)]:
        t, _ = sl.leaf_target_and_mass(np.array([a, .1]), np.array([b, .3]), "linear", d)
        assert abs(t - d * np.sqrt(3) * (a + b - 1)) < 1e-10
    # smooth_step: closed form via  int tanh(k(x-.5)) dx = log cosh(k(x-.5)) / k
    k = cfg.SMOOTH_STEP_K
    a, b = .3, .8
    exact = (np.log(np.cosh(k * (b - .5))) - np.log(np.cosh(k * (a - .5)))) / (k * (b - a)) / sl._TANH_SD
    t, _ = sl.leaf_target_and_mass(np.array([a, 0]), np.array([b, 1.]), "smooth_step", d)
    assert abs(t - d * exact) < 1e-10
    # noise covariates change the mass, not the target
    t3, m3 = sl.leaf_target_and_mass(np.array([a, 0, .5]), np.array([b, 1., 1.]), "smooth_step", d)
    assert abs(t3 - t) < 1e-14 and abs(m3 - .25) < 1e-12
    # Monte Carlo cross-check on awkward rectangles (incl. the steep part of smooth_interaction)
    rng = np.random.default_rng(0)
    for lo, hi in [(np.array([.2, .35]), np.array([.8, .9])), (np.array([.25, .3]), np.array([.4, .45]))]:
        Xm = rng.uniform(lo, hi, size=(2_000_000, 2))
        for eff in cfg.CONTINUOUS_EFFECTS:
            t, _ = sl.leaf_target_and_mass(lo, hi, eff, d)
            assert abs(t - sl.tau_fun(Xm, eff, d).mean()) < 3e-3, eff


def test_v3_study_design():
    # the three v1 rules keep their exact settings
    assert cfg.RESTRICTIONS["main"] == dict(max_depth=3, min_per_arm=10, min_frac=0.10)
    assert cfg.RESTRICTIONS["strict"] == dict(max_depth=3, min_per_arm=20, min_frac=0.20)
    assert cfg.RESTRICTIONS["none"] == dict(max_depth=3, min_per_arm=1, min_frac=0.00)
    for name, spec in cfg.STUDIES.items():
        keys = [c.key for c in spec["cells"]]
        assert len(keys) == len(set(keys)), name                       # no duplicated cell
        assert all(c.restriction in cfg.RESTRICTIONS for c in spec["cells"]), name
    S = cfg.STUDIES
    assert len(S["main"]["cells"]) == 24 and len(S["snr"]["cells"]) == 40
    assert len(S["h3"]["cells"]) == 11 * 9 and len(S["depth"]["cells"]) == 20 * 4
    # main = v1 core cells + v2 continuous cells (same data streams)
    v1_core = {f"{a}_d{d:g}_s{s:g}_n1000_pn0" for a in ("thr", "int") for d in (0, .5, 1.5) for s in (.5, 2)}
    assert v1_core <= {c.data_key for c in S["main"]["cells"]}
    # H3 and depth rules vary only the tree, never the dataset: each scenario has one data stream
    for st, k in (("h3", 9), ("depth", 4)):
        by_data = {}
        for c in S[st]["cells"]:
            by_data.setdefault(c.data_key, set()).add(c.restriction)
        assert all(len(v) == k for v in by_data.values()), st
    # depth-5 trees respect the cap and the rules
    rng = np.random.default_rng(11)
    X, W, Y = sl.simulate(rng, 2000, "linear", 3.0, 0.5)
    r = cfg.RESTRICTIONS[cfg.rule_name(5, 10, 0.10)]
    tree = sl.fit_tree(X, W, Y, **r)
    assert tree.depth.max() <= 5 and len(tree.leaves) > 8
    _check_rules(tree, X, W, Y, r["min_per_arm"], r["min_frac"])


def test_mse_decomposition_and_continuous_rows():
    for eff in ("smooth_interaction", "threshold"):
        cell = cfg.Cell(eff, 1.5, 0.5)
        reps, leaves, _ = sl.run_replicate(cell, 0, cfg.PROCS_QGRID, n_test=20_000)
        assert [r["method"] for r in reps] == cfg.PROCS_QGRID
        for r in reps:
            # approximation + estimation = total, up to the (mean-zero) test-sample cross term
            assert abs(r["mse_approx"] + r["mse_est"] - r["mse"]) < 0.05 * r["mse"] + 1e-3, r
            if eff in cfg.STEP_EFFECTS and r["method"] == "adaptive":
                assert r["mse_approx"] < 0.05          # strong clean signal: tree ~ finds the true partition
            if eff in cfg.CONTINUOUS_EFFECTS:
                assert r["mse_approx"] > 0 and np.isnan(r["root_recovered"])
        for proc in cfg.PROCS_QGRID:
            assert abs(sum(l["mass"] for l in leaves if l["method"] == proc) - 1.0) < 1e-9


def test_v1_results_reproduced_and_keys_unique():
    # v2 must give exactly the v1 numbers for the v1 design (same seeds, nested permutation)
    assert cfg.Cell("threshold", .5, 2).data_key == "thr_d0.5_s2_n1000_pn0"
    assert cfg.Cell("interaction", .5, 2).data_key == "int_d0.5_s2_n1000_pn0"
    keys = [c.data_key for s in cfg.STUDIES.values() for c in s["cells"]]
    effects = {c.effect for s in cfg.STUDIES.values() for c in s["cells"]}
    assert effects == set(cfg.STEP_EFFECTS + cfg.CONTINUOUS_EFFECTS)
    assert len({(k, e) for k, e in zip(keys, [c.effect for s in cfg.STUDIES.values() for c in s["cells"]])}) \
        == len(set(keys))                              # one data stream <-> one effect
    import pandas as pd
    cell = cfg.Cell("interaction", 1.5, 2.0)
    a = pd.DataFrame(sl.run_replicate(cell, 3, cfg.PROCS_ALL, n_test=500)[0]).set_index("method")
    b = pd.DataFrame(sl.run_replicate(cell, 3, cfg.PROCS_QGRID, n_test=500)[0]).set_index("method")
    pd.testing.assert_frame_equal(a, b.loc[a.index], check_exact=True)


# --------------------------------------------------------------------------
# 3. tree structure and stopping rules
# --------------------------------------------------------------------------
def _check_rules(tree, X, W, Y, k, frac):
    S = sl.node_stats(tree, X, W, Y)
    for node in range(tree.n_nodes):
        if tree.feature[node] < 0:
            continue
        P, L, R = S[node], S[tree.left[node]], S[tree.right[node]]
        nP = P[0] + P[1]
        for C in (L, R):
            assert C[0] >= k and C[1] >= k, "child below per-arm minimum"
            assert C[0] + C[1] >= frac * nP - 1e-9, "child below parent-fraction minimum"


def test_max_depth_and_restrictions_hold():
    rng = np.random.default_rng(3)
    for eff in ("threshold", "interaction"):
        X, W, Y = sl.simulate(rng, 1000, eff, 1.5, 0.5)
        for name, r in cfg.RESTRICTIONS.items():
            tree = sl.fit_tree(X, W, Y, **r)
            assert tree.depth.max() <= r["max_depth"]
            assert len(tree.leaves) <= 2 ** r["max_depth"]
            _check_rules(tree, X, W, Y, r["min_per_arm"], r["min_frac"])
    # strong signal + low noise: the interaction tree should use the full depth-2 structure
    X, W, Y = sl.simulate(rng, 1000, "interaction", 1.5, 0.5)
    tree = sl.fit_tree(X, W, Y, **cfg.RESTRICTIONS["main"])
    assert tree.feature[0] == 0 and abs(tree.cut[0] - 0.5) <= 0.05


def test_depth_cap_is_binding():
    # a continuous effect keeps rewarding splits, so the depth cap must be what stops the tree
    rng = np.random.default_rng(4)
    n = 4000
    X = rng.random((n, 2)); W = rng.integers(0, 2, n).astype(float)
    Y = W * 6 * X[:, 0] + rng.normal(0, .3, n)
    tree = sl.fit_tree(X, W, Y, max_depth=3, min_per_arm=10, min_frac=0.10)
    assert tree.depth.max() == 3 and len(tree.leaves) == 8


def test_terminal_when_no_admissible_split():
    rng = np.random.default_rng(5)
    # 15 treated / 15 control: a split needs >=10 per arm in BOTH children => impossible
    X = rng.random((30, 2)); W = np.r_[np.ones(15), np.zeros(15)]; Y = rng.normal(size=30)
    tree = sl.fit_tree(X, W, Y, **cfg.RESTRICTIONS["main"])
    assert tree.n_nodes == 1 and len(tree.leaves) == 1


def test_terminal_when_gain_nonpositive():
    rng = np.random.default_rng(6)
    n = 400
    X = rng.random((n, 2)); W = rng.integers(0, 2, n).astype(float)
    Y = np.zeros(n)                                         # every tau-hat is exactly 0 => gain 0
    tree = sl.fit_tree(X, W, Y, **cfg.RESTRICTIONS["main"])
    assert tree.n_nodes == 1


def test_apply_routes_with_le_cut():
    # hand-built tree: root splits X1 at .5 ; right child splits X2 at .25
    lo0, hi0 = np.zeros(2), np.ones(2)
    t = sl.Tree(feature=[0, -1, 1, -1, -1], cut=[.5, np.nan, .25, np.nan, np.nan],
                left=[1, -1, 3, -1, -1], right=[2, -1, 4, -1, -1], parent=[-1, 0, 0, 2, 2],
                depth=[0, 1, 1, 2, 2],
                lo=[lo0, [0, 0], [.5, 0], [.5, 0], [.5, .25]],
                hi=[hi0, [.5, 1], [1, 1], [1, .25], [1, 1]], gain=[1, np.nan, 1, np.nan, np.nan])
    pts = np.array([[.1, .9], [.5, .1], [.6, .25], [.6, .26]])
    assert list(t.apply(pts)) == [1, 1, 3, 4]               # x <= cut goes left (inclusive)


# --------------------------------------------------------------------------
# 4. honest estimation
# --------------------------------------------------------------------------
def test_honest_tree_uses_only_split_sample_and_estimates_on_other():
    rng = np.random.default_rng(7)
    X, W, Y = sl.simulate(rng, 1000, "threshold", 1.5, 2.0)
    perm = rng.permutation(1000)
    si, ei = sl._procedure_split("honest_q0.50", 1000, perm)
    assert len(si) == 500 and len(ei) == 500 and not set(si) & set(ei)
    tree = sl.fit_tree(X[si], W[si], Y[si], **cfg.RESTRICTIONS["main"])
    # tree must equal the adaptive tree fit on exactly the split sample
    tree2 = sl.fit_tree(X[perm[:500]], W[perm[:500]], Y[perm[:500]], **cfg.RESTRICTIONS["main"])
    assert np.array_equal(tree.feature, tree2.feature) and np.allclose(tree.cut, tree2.cut, equal_nan=True)
    # leaf estimates == manual difference in means on the ESTIMATION sample
    S = sl.node_stats(tree, X[ei], W[ei], Y[ei])
    est, fell = sl.point_estimates(tree, S)
    leaf_of = tree.apply(X[ei])
    for k in tree.leaves:
        m = leaf_of == k
        manual = Y[ei][m & (W[ei] == 1)].mean() - Y[ei][m & (W[ei] == 0)].mean()
        assert abs(est[k] - manual) < 1e-10 and not fell[k]


def test_nested_honest_splits_and_proc_names():
    perm = np.random.default_rng(0).permutation(1000)
    s25, _ = sl._procedure_split("honest_q0.25", 1000, perm)
    s50, _ = sl._procedure_split("honest_q0.50", 1000, perm)
    s75, _ = sl._procedure_split("honest_q0.75", 1000, perm)
    assert (len(s25), len(s50), len(s75)) == (250, 500, 750)
    assert set(s25) <= set(s50) <= set(s75)
    assert [cfg.honest_name(q) for q in cfg.HONEST_QS] == ["honest_q0.25", "honest_q0.50", "honest_q0.75"]


def test_fallback_to_ancestor_when_arm_is_empty():
    lo0, hi0 = np.zeros(2), np.ones(2)
    t = sl.Tree([0, -1, -1], [.5, np.nan, np.nan], [1, -1, -1], [2, -1, -1], [-1, 0, 0], [0, 1, 1],
                [lo0, [0, 0], [.5, 0]], [hi0, [.5, 1], [1, 1]], [1, np.nan, np.nan])
    X = np.array([[.1, .1], [.2, .2], [.3, .3], [.4, .4], [.6, .5], [.7, .5]])
    W = np.array([1, 0, 1, 0, 1, 1.])                      # right leaf has NO controls
    Y = np.array([3, 1, 3, 1, 10, 10.])
    S = sl.node_stats(t, X, W, Y)
    est, fell = sl.point_estimates(t, S)
    assert abs(est[1] - 2.0) < 1e-12 and not fell[1]
    root = (3 + 3 + 10 + 10) / 4 - (1 + 1) / 2             # 6.5 - 1 = 5.5
    assert abs(est[2] - root) < 1e-12 and fell[2]


# --------------------------------------------------------------------------
# 5. Welch intervals and availability
# --------------------------------------------------------------------------
def test_welch_matches_scipy():
    rng = np.random.default_rng(8)
    t = sl.root_only_tree(2)
    for n1, n0, s1, s0 in [(12, 15, 1.0, 3.0), (200, 150, 0.5, 2.0), (10, 10, 2.0, 2.0)]:
        y1, y0 = rng.normal(1, s1, n1), rng.normal(0, s0, n0)
        X = np.zeros((n1 + n0, 2)); W = np.r_[np.ones(n1), np.zeros(n0)]; Y = np.r_[y1, y0]
        S = sl.node_stats(t, X, W, Y)
        av, lo, hi = sl.welch_intervals(S, t.leaves, 10)
        ci = stats.ttest_ind(y1, y0, equal_var=False).confidence_interval(0.95)
        assert av[0] and abs(lo[0] - ci.low) < 1e-9 and abs(hi[0] - ci.high) < 1e-9


def test_availability_requires_10_treated_and_10_control():
    t = sl.root_only_tree(2)
    X = np.zeros((40, 2))
    for n1, n0, expect in [(10, 10, True), (9, 30, False), (30, 9, False), (10, 30, True)]:
        W = np.r_[np.ones(n1), np.zeros(n0)]; Y = np.random.default_rng(0).normal(size=n1 + n0)
        S = sl.node_stats(t, np.zeros((n1 + n0, 2)), W, Y)
        assert bool(sl.welch_intervals(S, t.leaves, 10)[0][0]) is expect


# --------------------------------------------------------------------------
# 6. replicate driver
# --------------------------------------------------------------------------
def test_replicate_is_reproducible_and_chunk_independent():
    cell = cfg.Cell("interaction", 1.5, 0.5)
    a = sl.run_replicate(cell, 7, cfg.PROCS_ALL, n_test=500)
    b = sl.run_replicate(cell, 7, cfg.PROCS_ALL, n_test=500)
    c = sl.run_replicate(cell, 8, cfg.PROCS_ALL, n_test=500)
    import pandas as pd                                    # NaN-aware comparison (NaN != NaN in dicts)
    for k in range(3):
        pd.testing.assert_frame_equal(pd.DataFrame(a[k]), pd.DataFrame(b[k]), check_exact=True)
    assert not pd.DataFrame(a[0]).mse.equals(pd.DataFrame(c[0]).mse)


def test_h3_restrictions_share_datasets():
    base = cfg.Cell("threshold", 0.0, 2.0, restriction="main")
    strict = cfg.Cell("threshold", 0.0, 2.0, restriction="strict")
    assert base.seed_id == strict.seed_id and base.key != strict.key


def test_leaf_masses_sum_to_one_and_rows_complete():
    cell = cfg.Cell("interaction", 0.5, 2.0, p_noise=3)
    reps, leaves, pts = sl.run_replicate(cell, 0, cfg.PROCS_ALL, n_test=500)
    assert [r["method"] for r in reps] == cfg.PROCS_ALL
    for proc in cfg.PROCS_ALL:
        assert abs(sum(l["mass"] for l in leaves if l["method"] == proc) - 1.0) < 1e-9
    ns = [r for r in reps if r["method"] == cfg.PROC_NOSPLIT][0]
    assert ns["n_leaves"] == 1 and np.isnan(ns["root_recovered"])
    assert len(pts) == len(cfg.PROCS_ALL)


def test_nosplit_interval_has_nominal_coverage():
    cell = cfg.Cell("threshold", 0.0, 2.0)                 # tau == 0 everywhere; target = 0
    hits = []
    for rep in range(600):
        _, leaves, _ = sl.run_replicate(cell, rep, [cfg.PROC_NOSPLIT], n_test=100)
        hits.append(leaves[0]["cover"])
    cov = float(np.mean(hits))                             # SE ~ 0.9%
    assert 0.925 < cov < 0.975, cov


def test_adaptive_overfits_under_null_honest_does_not():
    # Sanity under the null (delta = 0): split trees only fit noise, so the no-split constant
    # estimator has lower CATE MSE than the adaptive tree, and the naive adaptive leaf
    # intervals undercover relative to honest ones (H2 direction).
    cell = cfg.Cell("threshold", 0.0, 2.0)
    cov = {"adaptive": [], "honest_q0.50": []}
    mse = {k: [] for k in ("adaptive", "honest_q0.50", "nosplit")}
    for rep in range(200):
        r, l, _ = sl.run_replicate(cell, rep, ["adaptive", "honest_q0.50", "nosplit"], n_test=2000)
        for row in r:
            mse[row["method"]].append(row["mse"])
        for proc in cov:
            rows = [x for x in l if x["method"] == proc and x["avail"]]
            if rows:
                w = np.array([x["mass"] for x in rows]); c = np.array([x["cover"] for x in rows])
                cov[proc].append(float((w * c).sum() / w.sum()))
    assert np.mean(mse["nosplit"]) < np.mean(mse["adaptive"])
    assert np.mean(cov["adaptive"]) < np.mean(cov["honest_q0.50"])      # naive adaptive undercovers


if __name__ == "__main__":
    import time
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for name, fn in tests:
        t0 = time.time(); fn(); print(f"PASS  {name:60s} {time.time() - t0:5.1f}s")
    print(f"\nall {len(tests)} tests passed")
