"""window_ls.py
One least-squares solve in the parallelogram basis replaces
'triangulate each corner, then (weighted) project onto the
parallelogram subspace'. It also works when a corner is seen by
fewer than two cameras (even zero), provided the system has full rank.
obs is a list of rays (k, C, d): k is the corner index 0..3 in cyclic
order (bottom-left, bottom-right, top-right, top-left; a Z order makes
"height" a diagonal), C is the camera centre, d is the ray direction
(any length); metres.
"""
import numpy as np


S = np.eye(12).reshape(4, 3, 12)
B_FREE = np.eye(12)
B_PAR = np.kron(np.array([[1, 0, 0],
                         [1, 1, 0],
                         [1, 1, 1],
                         [1, 0, 1]]), np.eye(3))
ALPHA = 0.05


def ray_weights(obs, X):
    """1 / camera-to-corner distance: turns each ray residual into an angle.
    """
    return np.array([1 / max(np.linalg.norm(X[k] - C), 1e-6)
                     for k, C, _ in obs])


def f3_pvalue(F3, dof):
    """P(chi2_3 / (chi2_dof / dof) > F3); exact for even dof
    (2n-12 always is).
    """
    if not np.isfinite(F3):
        return 0.0
    x = F3 / (F3 + dof)
    term, total = 1.0, 0.0
    for j in range(dof // 2):
        total += term
        term *= (1.5 + j) / (j + 1) * (1 - x)
    return 1 - x**1.5 * total


def fit(obs, B, w=None):
    """One weighted least-squares solve for X = B p.
    Returns X (4x3), p, M, rss, rank, sv.
    """
    n = len(obs)
    w = np.ones(n) if w is None else np.asarray(w)
    M = np.empty((3 * n, B.shape[1]))
    b = np.empty(3 * n)
    for i, (k, C, d) in enumerate(obs):
        d = np.asarray(d, dtype=float)
        norm = np.linalg.norm(d)
        if norm == 0:
            raise ValueError("zero ray direction")
        d = d / norm
        Q = np.eye(3) - np.outer(d, d)
        rows = slice(3 * i, 3 * i + 3)
        M[rows] = w[i] * Q @ S[k] @ B
        b[rows] = w[i] * Q @ C
    p, _, rank, sv = np.linalg.lstsq(M, b, rcond=None)
    return dict(X=(B @ p).reshape(4, 3), p=p, M=M,
                rss=float(np.sum((M @ p - b)**2)),
                rank=int(rank), sv=sv)


def solve(obs):
    """Returns X, model ("parallelogram" or "free", chosen by an F-test
    at ALPHA), testable, F3, p, dof, width = |X1-X0|, height = |X3-X0|,
    their sd, cond.
    """
    n = len(obs)
    h0 = fit(obs, B_PAR)
    if h0["rank"] < 9:
        raise ValueError("not enough rays")
    w = ray_weights(obs, h0["X"])
    hard, free = fit(obs, B_PAR, w), fit(obs, B_FREE, w)
    dof_f = 2 * n - 12
    testable = free["rank"] == 12 and dof_f >= 3
    F3 = 0.0
    if testable:
        delta = hard["rss"] - free["rss"]
        # Zero residual variance: infinity for improvement, else zero.
        F3 = delta / (free["rss"] / dof_f) if free["rss"] else (
            np.inf if delta > 0 else 0.0)
    p = f3_pvalue(F3, dof_f) if testable else 1.0
    use_free = testable and p < ALPHA
    r, B = (free, B_FREE) if use_free else (hard, B_PAR)
    X, M, sv = r["X"], r["M"], r["sv"]
    dof = 2 * n - B.shape[1]
    s2 = r["rss"] / dof if dof > 0 else np.nan
    cov = s2 * np.linalg.pinv(M.T @ M)

    def dimension(k):
        v = X[k] - X[0]
        length = np.linalg.norm(v)
        g = ((v / length) @ (S[k] - S[0]) @ B
             if length else np.full(B.shape[1], np.nan))
        return length, np.sqrt(np.maximum(g @ cov @ g, 0))

    width, width_sd = dimension(1)
    height, height_sd = dimension(3)
    return dict(X=X, model="free" if use_free else "parallelogram",
                testable=testable, F3=F3, p=p, dof=dof,
                width=width, height=height, width_sd=width_sd,
                height_sd=height_sd, cond=sv[0]/sv[-1])
