"""
Core library: DGP, greedy causal tree, honest estimation, Welch intervals,
exact leaf targets, and the per-replicate driver.  NumPy/SciPy only.

Conventions
-----------
* Treatment W in {0,1}, stored as float64 so it can be used arithmetically.
* A tree is stored as parallel arrays indexed by node id.  Children always have a
  larger id than their parent (nodes are created breadth-first), so a reverse loop
  over node ids is a valid bottom-up pass.
* A split sends x_j <= cut to the left child.
* Greedy criterion (same for every tree):
      gain = (n_L * tauhat_L^2 + n_R * tauhat_R^2) / n_P  -  tauhat_P^2
  where n_* are splitting-sample counts and tauhat_* are difference-in-means
  estimates computed on the splitting sample ("increase in node-size-weighted
  squared treatment-effect estimates").
* Depth: the root has depth 0; max_depth = 3 => at most 3 successive splits on any
  path, i.e. at most 8 leaves.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

import config as cfg

SPLIT_POINT = 0.5          # true threshold in the step-function DGPs
_SQRT2 = np.sqrt(2.0)
_SQRT3 = np.sqrt(3.0)

# Effect shapes.  STEP effects are themselves trees (piecewise constant on the four
# quadrants cut at 0.5), so a depth-3 tree can represent them exactly and "structure
# recovery" is well defined.  CONTINUOUS effects are not trees: any tree is only a
# piecewise-constant approximation, so CATE MSE is the natural accuracy measure.
STEP_EFFECTS = cfg.STEP_EFFECTS
CONTINUOUS_EFFECTS = cfg.CONTINUOUS_EFFECTS


def _gl_unit(n: int):
    """Gauss-Legendre nodes/weights on [0,1] (weights sum to 1)."""
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (x + 1.0), 0.5 * w


def _wa_sigma(x):
    """Wager & Athey (2018, JASA, Sec. 5) heterogeneity factor  1 + 1/(1+exp(-20(x-1/3)))."""
    return 1.0 + 1.0 / (1.0 + np.exp(-20.0 * (x - 1.0 / 3.0)))


# Standardising constants (mean 0, variance 1 under X ~ U(0,1)^2), computed once by
# 400-point Gauss-Legendre quadrature (accurate to ~1e-15 for these analytic integrands).
_U, _UW = _gl_unit(400)
_TANH_SD = float(np.sqrt(_UW @ np.tanh(cfg.SMOOTH_STEP_K * (_U - 0.5)) ** 2))   # mean is 0 by symmetry
_WA_M1 = float(_UW @ _wa_sigma(_U))            # E[sigma(X)]
_WA_M2 = float(_UW @ _wa_sigma(_U) ** 2)       # E[sigma(X)^2]
_WA_MEAN = _WA_M1 ** 2                         # E[sigma(X1) sigma(X2)]
_WA_SD = float(np.sqrt(_WA_M2 ** 2 - _WA_M1 ** 4))


# ==========================================================================
# 1. Data-generating process
# ==========================================================================
def g_fun(X: np.ndarray, effect: str) -> np.ndarray:
    """Standardised heterogeneity function g (mean 0, variance 1 under U(0,1) covariates).

    step effects (trees):
        threshold           u1                               u_j = 2 I(X_j > .5) - 1
        interaction         (u1 + u1 u2) / sqrt2
    continuous effects (not trees):
        linear              sqrt3 (2 X1 - 1)
        smooth_step         tanh(k (X1 - .5)) / sd           smooth version of `threshold`
                                                             (k = cfg.SMOOTH_STEP_K; k -> inf gives threshold)
        smooth_interaction  (s(X1) s(X2) - mean) / sd        s(x) = 1 + 1/(1+exp(-20(x-1/3)))
                                                             (Wager & Athey 2018 benchmark)
    """
    if effect == "threshold":
        return 2.0 * (X[:, 0] > SPLIT_POINT) - 1.0
    if effect == "interaction":
        u1 = 2.0 * (X[:, 0] > SPLIT_POINT) - 1.0
        u2 = 2.0 * (X[:, 1] > SPLIT_POINT) - 1.0
        return (u1 + u1 * u2) / _SQRT2
    if effect == "linear":
        return _SQRT3 * (2.0 * X[:, 0] - 1.0)
    if effect == "smooth_step":
        return np.tanh(cfg.SMOOTH_STEP_K * (X[:, 0] - 0.5)) / _TANH_SD
    if effect == "smooth_interaction":
        return (_wa_sigma(X[:, 0]) * _wa_sigma(X[:, 1]) - _WA_MEAN) / _WA_SD
    raise ValueError(f"unknown effect type: {effect}")


def tau_fun(X: np.ndarray, effect: str, delta: float) -> np.ndarray:
    return delta * g_fun(X, effect)


def m_fun(X: np.ndarray) -> np.ndarray:
    return X[:, 0] + X[:, 1]


def simulate(rng, n: int, effect: str, delta: float, sigma: float, p_noise: int = 0):
    """Y = m(X) + W tau(X) + eps; X_j ~ U(0,1) iid; W ~ Bernoulli(0.5); eps ~ N(0, sigma^2)."""
    X = rng.random((n, 2 + p_noise))
    W = rng.integers(0, 2, size=n).astype(np.float64)
    eps = rng.normal(0.0, sigma, size=n)
    Y = m_fun(X) + W * tau_fun(X, effect, delta) + eps
    return X, W, Y


# ==========================================================================
# 2. Leaf target tau_L = E[tau(X) | X in L] and leaf population mass P(L)
# ==========================================================================
_LEAF_GL_X, _LEAF_GL_W = _gl_unit(48)          # per-dimension rule for continuous effects
_LEAF_GL_W2 = np.outer(_LEAF_GL_W, _LEAF_GL_W).ravel()


def leaf_target_and_mass(lo: np.ndarray, hi: np.ndarray, effect: str, delta: float):
    """lo, hi: leaf rectangle bounds over ALL covariates, within [0,1]^p.

    tau depends only on (X1, X2), and covariates are independent, so noise covariates
    cancel from tau_L but still enter the leaf's population mass.
    * step effects: tau is constant on the four quadrants cut at 0.5, so tau_L is an
      exact mass-weighted average of four constants;
    * continuous effects: tau_L is the average of tau over the (X1, X2) rectangle,
      by a 48 x 48 tensor Gauss-Legendre rule (error < 1e-10 for these smooth shapes).
    """
    mass = float(np.prod(hi - lo))
    if effect in CONTINUOUS_EFFECTS:
        x1 = lo[0] + (hi[0] - lo[0]) * _LEAF_GL_X
        x2 = lo[1] + (hi[1] - lo[1]) * _LEAF_GL_X
        G1, G2 = np.meshgrid(x1, x2, indexing="ij")
        pts = np.column_stack([G1.ravel(), G2.ravel()])
        return float(_LEAF_GL_W2 @ tau_fun(pts, effect, delta)), mass
    if effect not in STEP_EFFECTS:
        raise ValueError(f"unknown effect type: {effect}")
    # mass of the leaf in the "low" (<=0.5) and "high" (>0.5) half of X1 and X2
    low, high = [], []
    for j in (0, 1):
        a, b = lo[j], hi[j]
        low.append(max(0.0, min(b, SPLIT_POINT) - max(a, 0.0)))
        high.append(max(0.0, b - max(a, SPLIT_POINT)))
    width12 = (hi[0] - lo[0]) * (hi[1] - lo[1])
    num = 0.0
    for i1, u1 in enumerate((-1.0, 1.0)):
        for i2, u2 in enumerate((-1.0, 1.0)):
            m1 = low[0] if i1 == 0 else high[0]
            m2 = low[1] if i2 == 0 else high[1]
            g = u1 if effect == "threshold" else (u1 + u1 * u2) / _SQRT2
            num += m1 * m2 * delta * g
    tau_L = num / width12
    return tau_L, mass


# ==========================================================================
# 3. Tree
# ==========================================================================
class Tree:
    """Flat-array binary tree."""

    def __init__(self, feature, cut, left, right, parent, depth, lo, hi, gain):
        self.feature = np.asarray(feature, dtype=np.int64)
        self.cut = np.asarray(cut, dtype=np.float64)
        self.left = np.asarray(left, dtype=np.int64)
        self.right = np.asarray(right, dtype=np.int64)
        self.parent = np.asarray(parent, dtype=np.int64)
        self.depth = np.asarray(depth, dtype=np.int64)
        self.lo = np.asarray(lo, dtype=np.float64)
        self.hi = np.asarray(hi, dtype=np.float64)
        self.gain = np.asarray(gain, dtype=np.float64)

    @property
    def n_nodes(self) -> int:
        return len(self.feature)

    @property
    def leaves(self) -> np.ndarray:
        return np.flatnonzero(self.feature < 0)

    def apply(self, X: np.ndarray) -> np.ndarray:
        """Terminal-node id for each row of X."""
        node = np.zeros(X.shape[0], dtype=np.int64)
        for k in range(self.n_nodes):          # parents before children
            j = self.feature[k]
            if j < 0:
                continue
            at_k = np.flatnonzero(node == k)
            if at_k.size == 0:
                continue
            go_left = X[at_k, j] <= self.cut[k]
            node[at_k] = np.where(go_left, self.left[k], self.right[k])
        return node


def root_only_tree(p: int) -> Tree:
    """A single-leaf tree (used for the no-split estimator)."""
    return Tree([-1], [np.nan], [-1], [-1], [-1], [0], [np.zeros(p)], [np.ones(p)], [np.nan])


def best_split(X, w, y, idx, min_per_arm: int, min_frac: float):
    """Best admissible split of the node whose splitting observations are `idx`.

    Returns (gain, feature, cut) or None if NO candidate split satisfies the
    restrictions.  Candidate cuts are midpoints between consecutive distinct
    sorted values of each covariate.
    """
    m = idx.size
    Xn, wn, yn = X[idx], w[idx], y[idx]
    n1T = wn.sum()
    n0T = m - n1T
    if n1T < 2 * min_per_arm or n0T < 2 * min_per_arm or m < 2:
        return None
    s1T = (yn * wn).sum()
    s0T = yn.sum() - s1T
    tau_P = s1T / n1T - s0T / n0T
    child_min = min_frac * m - 1e-9                      # float-safe ">= 10% of parent"
    pos = np.arange(1, m + 1, dtype=np.float64)

    best = None
    for j in range(X.shape[1]):
        order = np.argsort(Xn[:, j], kind="stable")
        xs, ws, ys = Xn[order, j], wn[order], yn[order]
        c1 = np.cumsum(ws)                               # treated in the first i+1 obs
        c0 = pos - c1
        s1 = np.cumsum(ys * ws)
        s0 = np.cumsum(ys) - s1
        n1L, n0L = c1[:-1], c0[:-1]                      # candidate i = 0..m-2
        n1R, n0R = n1T - n1L, n0T - n0L
        nL = n1L + n0L
        nR = m - nL
        ok = ((xs[:-1] < xs[1:])
              & (n1L >= min_per_arm) & (n0L >= min_per_arm)
              & (n1R >= min_per_arm) & (n0R >= min_per_arm)
              & (nL >= child_min) & (nR >= child_min))
        ii = np.flatnonzero(ok)
        if ii.size == 0:
            continue
        tauL = s1[ii] / n1L[ii] - s0[ii] / n0L[ii]
        tauR = (s1T - s1[ii]) / n1R[ii] - (s0T - s0[ii]) / n0R[ii]
        gain = (nL[ii] * tauL ** 2 + nR[ii] * tauR ** 2) / m - tau_P ** 2
        a = int(np.argmax(gain))
        if best is None or gain[a] > best[0]:
            i = ii[a]
            best = (float(gain[a]), j, 0.5 * (xs[i] + xs[i + 1]))
    return best


def fit_tree(X, w, y, max_depth: int = 3, min_per_arm: int = 10, min_frac: float = 0.10,
             tol: float = 1e-10) -> Tree:
    """Greedy tree on the splitting sample (X, w, y). A node is terminal when it is at
    max_depth, when no candidate split satisfies the restrictions, or when the largest
    admissible gain is <= tol."""
    p = X.shape[1]
    feature, cut, left, right = [-1], [np.nan], [-1], [-1]
    parent, depth, gain = [-1], [0], [np.nan]
    lo, hi = [np.zeros(p)], [np.ones(p)]
    members = [np.arange(y.size)]

    i = 0
    while i < len(feature):                              # list grows as children are added
        if depth[i] < max_depth:
            sp = best_split(X, w, y, members[i], min_per_arm, min_frac)
            if sp is not None and sp[0] > tol:
                g, j, c = sp
                idx = members[i]
                go_left = X[idx, j] <= c
                feature[i], cut[i], gain[i] = j, c, g
                for side_idx, is_left in ((idx[go_left], True), (idx[~go_left], False)):
                    child = len(feature)
                    (left if is_left else right)[i] = child
                    feature.append(-1); cut.append(np.nan)
                    left.append(-1); right.append(-1)
                    parent.append(i); depth.append(depth[i] + 1); gain.append(np.nan)
                    clo, chi = lo[i].copy(), hi[i].copy()
                    if is_left:
                        chi[j] = c
                    else:
                        clo[j] = c
                    lo.append(clo); hi.append(chi)
                    members.append(side_idx)
        i += 1
    return Tree(feature, cut, left, right, parent, depth, lo, hi, gain)


# ==========================================================================
# 4. Leaf estimation on an (honest or adaptive) estimation sample
# ==========================================================================
def node_stats(tree: Tree, X, w, y) -> np.ndarray:
    """Sufficient statistics per node on the estimation sample:
    columns = [n_treated, n_control, sum_y_treated, sum_y_control, sumsq_treated, sumsq_control].
    Internal-node rows are the sum of their children (so ancestors can be used as fallbacks)."""
    leaf_id = tree.apply(X)
    nn = tree.n_nodes
    S = np.zeros((nn, 6))
    wc = 1.0 - w
    S[:, 0] = np.bincount(leaf_id, weights=w, minlength=nn)
    S[:, 1] = np.bincount(leaf_id, weights=wc, minlength=nn)
    S[:, 2] = np.bincount(leaf_id, weights=y * w, minlength=nn)
    S[:, 3] = np.bincount(leaf_id, weights=y * wc, minlength=nn)
    S[:, 4] = np.bincount(leaf_id, weights=y * y * w, minlength=nn)
    S[:, 5] = np.bincount(leaf_id, weights=y * y * wc, minlength=nn)
    for k in range(nn - 1, -1, -1):
        if tree.feature[k] >= 0:
            S[k] = S[tree.left[k]] + S[tree.right[k]]
    return S


def point_estimates(tree: Tree, S: np.ndarray):
    """Leaf difference-in-means. If a leaf has no treated or no control estimation unit
    (only possible in honest trees with small leaves) fall back to the nearest ancestor
    that has both arms.  Returns (est[node], fell_back[node]); NaN for internal nodes."""
    nn = tree.n_nodes
    est = np.full(nn, np.nan)
    fell = np.zeros(nn, dtype=bool)
    for k in tree.leaves:
        j = k
        while j >= 0:
            n1, n0 = S[j, 0], S[j, 1]
            if n1 >= 1 and n0 >= 1:
                est[k] = S[j, 2] / n1 - S[j, 3] / n0
                fell[k] = (j != k)
                break
            j = tree.parent[j]
    return est, fell


def welch_intervals(S: np.ndarray, leaves: np.ndarray, min_arm: int, level: float = 0.95):
    """Marginal Welch t intervals for the leaf difference in means.
    Available only if the leaf has >= min_arm treated and >= min_arm control estimation obs.
    Returns arrays (avail, lo, hi), aligned with `leaves`."""
    assert min_arm >= 2
    n1, n0 = S[leaves, 0], S[leaves, 1]
    avail = (n1 >= min_arm) & (n0 >= min_arm)
    lo = np.full(leaves.size, np.nan)
    hi = np.full(leaves.size, np.nan)
    if avail.any():
        a = avail
        n1a, n0a = n1[a], n0[a]
        m1 = S[leaves[a], 2] / n1a
        m0 = S[leaves[a], 3] / n0a
        var1 = np.maximum((S[leaves[a], 4] - n1a * m1 ** 2) / (n1a - 1), 0.0)
        var0 = np.maximum((S[leaves[a], 5] - n0a * m0 ** 2) / (n0a - 1), 0.0)
        v1, v0 = var1 / n1a, var0 / n0a
        se = np.sqrt(v1 + v0)
        with np.errstate(divide="ignore", invalid="ignore"):
            df = (v1 + v0) ** 2 / (v1 ** 2 / (n1a - 1) + v0 ** 2 / (n0a - 1))
        df = np.where(np.isfinite(df), df, n1a + n0a - 2)
        tcrit = stats.t.ppf(0.5 + level / 2.0, df)
        d = m1 - m0
        lo[a] = d - tcrit * se
        hi[a] = d + tcrit * se
    return avail, lo, hi


# ==========================================================================
# 5. One replicate: simulate once, fit every procedure on the same data
# ==========================================================================
def _procedure_split(proc: str, n: int, perm: np.ndarray):
    """Return (splitting_idx, estimation_idx) for a procedure."""
    if proc == cfg.PROC_ADAPTIVE or proc == cfg.PROC_NOSPLIT:
        allidx = np.arange(n)
        return allidx, allidx
    q = float(proc.split("_q")[1])
    n_split = int(round(q * n))
    return perm[:n_split], perm[n_split:]       # nested across q (same permutation)


def replicate_rng(cell: cfg.Cell, rep: int) -> np.random.Generator:
    """Independent, reproducible stream per (cell data stream, replicate) --
    results do not depend on how replicates are chunked across SLURM tasks."""
    return np.random.default_rng(np.random.SeedSequence([cfg.BASE_SEED, cell.seed_id, rep]))


def selected_points(p_noise: int) -> np.ndarray:
    pts = np.full((len(cfg.SELECTED_POINTS), 2 + p_noise), 0.5)
    pts[:, :2] = np.asarray(cfg.SELECTED_POINTS)
    return pts


def run_replicate(cell: cfg.Cell, rep: int, procs: list[str], n_test: int = cfg.N_TEST):
    """Returns (rep_rows, leaf_rows, point_rows): lists of dicts (one per procedure / leaf)."""
    rules = cfg.RESTRICTIONS[cell.restriction]
    p = 2 + cell.p_noise
    rng = replicate_rng(cell, rep)
    X, W, Y = simulate(rng, cell.n, cell.effect, cell.delta, cell.sigma, cell.p_noise)
    perm = rng.permutation(cell.n)                      # honest splits (nested over q)
    Xt = rng.random((n_test, p))                        # fresh test covariates
    tau_t = tau_fun(Xt, cell.effect, cell.delta)
    Xp = selected_points(cell.p_noise)

    meta = dict(cell=cell.key, effect=cell.effect, delta=cell.delta, sigma=cell.sigma,
                n=cell.n, p_noise=cell.p_noise, restriction=cell.restriction, rep=rep)
    rep_rows, leaf_rows, point_rows = [], [], []

    for proc in procs:
        si, ei = _procedure_split(proc, cell.n, perm)
        if proc == cfg.PROC_NOSPLIT:
            tree = root_only_tree(p)
        else:
            tree = fit_tree(X[si], W[si], Y[si], **rules)

        S = node_stats(tree, X[ei], W[ei], Y[ei])
        est, fell = point_estimates(tree, S)
        leaves = tree.leaves
        avail, ci_lo, ci_hi = welch_intervals(S, leaves, cfg.CI_MIN_ARM)

        # ---- leaf targets tau_L (population average of tau over each leaf) -------
        tauL = np.full(tree.n_nodes, np.nan)
        massL = np.full(tree.n_nodes, np.nan)
        for k in leaves:
            tauL[k], massL[k] = leaf_target_and_mass(tree.lo[k], tree.hi[k], cell.effect, cell.delta)

        # ---- CATE accuracy on the fresh test draws -------------------------------
        leaf_t = tree.apply(Xt)
        err = est[leaf_t] - tau_t
        abs_err = np.abs(err)
        # MSE = approximation error  E[(tau_L(X) - tau(X))^2]      (partition too coarse)
        #     + estimation error     E[(tauhat_L(X) - tau_L(X))^2] (noisy leaf means)
        # (cross term is 0 in population because tau_L is the leaf mean of tau; on the
        #  finite test sample the two parts add up to mse up to Monte Carlo error)
        mse_approx = float(np.mean((tauL[leaf_t] - tau_t) ** 2))
        mse_est = float(np.mean((est[leaf_t] - tauL[leaf_t]) ** 2))
        # Leaf intervals target tau_L, not tau(x).  When tau is continuous, also record how
        # often the interval of x's leaf covers the individual effect tau(x) (test draws in
        # leaves with an available interval).
        ci_lo_node = np.full(tree.n_nodes, np.nan); ci_lo_node[leaves] = ci_lo
        ci_hi_node = np.full(tree.n_nodes, np.nan); ci_hi_node[leaves] = ci_hi
        av_node = np.zeros(tree.n_nodes, dtype=bool); av_node[leaves] = avail
        av_t = av_node[leaf_t]
        if av_t.any():
            hit = (ci_lo_node[leaf_t] <= tau_t) & (tau_t <= ci_hi_node[leaf_t])
            pointwise_cov = float(hit[av_t].mean())
        else:
            pointwise_cov = np.nan
        # ---- repeated-sample points -----------------------------------------------
        pt_est = est[tree.apply(Xp)]

        # ---- root-split recovery (only defined when the true effect IS a tree) ----
        if proc == cfg.PROC_NOSPLIT:
            root_rec, root_feat, root_cut = np.nan, -1, np.nan
        elif tree.feature[0] < 0:
            root_rec, root_feat, root_cut = 0.0, -1, np.nan
        else:
            root_feat, root_cut = int(tree.feature[0]), float(tree.cut[0])
            root_rec = float(root_feat == 0 and abs(root_cut - SPLIT_POINT) <= cfg.ROOT_CUT_TOL)
        if cell.effect not in STEP_EFFECTS:
            root_rec = np.nan          # no "true" split exists; root_feature/root_cut still kept

        rep_rows.append(dict(
            **meta, method=proc,
            n_leaves=int(leaves.size), max_depth_used=int(tree.depth[leaves].max()),
            n_avail=int(avail.sum()), n_fallback=int(fell[leaves].sum()),
            mse=float(np.mean(err ** 2)), mse_approx=mse_approx, mse_est=mse_est,
            abs_err_p95=float(np.quantile(abs_err, 0.95)),
            abs_err_p99=float(np.quantile(abs_err, 0.99)),
            abs_err_max=float(abs_err.max()),
            avail_frac_test=float(av_t.mean()), pointwise_cov=pointwise_cov,
            root_recovered=root_rec, root_feature=root_feat, root_cut=root_cut,
            n_split_obs=int(si.size), n_est_obs=int(ei.size),
        ))

        point_rows.append(dict(**meta, method=proc,
                               **{f"pt{k}": float(v) for k, v in enumerate(pt_est)}))

        for a, k in enumerate(leaves):
            tau_L, mass = tauL[k], massL[k]
            if avail[a]:
                cover = float(ci_lo[a] <= tau_L <= ci_hi[a])
                width = float(ci_hi[a] - ci_lo[a])
            else:
                cover, width = np.nan, np.nan
            leaf_rows.append(dict(
                **meta, method=proc, node=int(k), depth=int(tree.depth[k]),
                n_treated_est=int(S[k, 0]), n_control_est=int(S[k, 1]),
                mass=mass, tau_L=float(tau_L), est=float(est[k]),
                avail=int(avail[a]), ci_lo=float(ci_lo[a]), ci_hi=float(ci_hi[a]),
                cover=cover, width=width, fallback=int(fell[k]),
            ))
    return rep_rows, leaf_rows, point_rows
