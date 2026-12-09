"""check_window_ls.py: synthetic regression tests for window_ls."""
import numpy as np
from window_ls import S, B_FREE, B_PAR, fit, solve


rng = np.random.default_rng(0)
I = np.eye(3)
G = np.hstack([I, -I, I, -I])
P = np.eye(12) - G.T @ np.linalg.solve(G @ G.T, G)
X_TRUE = np.array([[0., 0., 0.], [1.2, 0., 0.],
                   [1.2, 0., 1.], [0., 0., 1.]])
X_TRUE += np.array([0., 0., 1.5]) - X_TRUE.mean(axis=0)
SIGMA = 1 / 800




def unit(x):
    return x / np.linalg.norm(x)
def noisy_ray(d):
    """Isotropic Gaussian angular noise in the ray's tangent plane."""
    d = unit(d)
    e = rng.normal(size=3)
    e = SIGMA * (e - d * (d @ e))
    theta = np.linalg.norm(e)
    return np.cos(theta) * d + np.sinc(theta / np.pi) * e




def scene(X=X_TRUE, n=5, dmin=2., dmax=6., mixed=False):
    if mixed:
        depths = np.r_[rng.uniform(1.5, 2., 2), rng.uniform(7., 9., 3)]
    else:
        depths = rng.uniform(dmin, dmax, n)
    cameras = np.column_stack([
        rng.uniform(-2.5, 2.5, len(depths)),
        -depths,
        rng.uniform(0.5, 2.5, len(depths)),
    ])
    return [(k, C, noisy_ray(X[k] - C))
            for C in cameras for k in range(4)]




def width(X):
    return np.linalg.norm(X[1] - X[0])




def depth_weights(obs, X):
    """Inverse estimated along-ray depth, without ground-truth leakage."""
    return np.array([1. / ((X[k] - C) @ unit(d)) for k, C, d in obs])




def test_equivalence(obs):
    Xhat = fit(obs, B_FREE)["X"].reshape(12)
    A = np.zeros((12, 12))
    for k, C, d in obs:
        d = unit(d)
        A += S[k].T @ (I - np.outer(d, d)) @ S[k]
    H = np.linalg.solve(A, G.T)
    Z = Xhat - H @ np.linalg.solve(G @ H, G @ Xhat)
    Y = fit(obs, B_PAR)["X"].reshape(12)
    err = np.max(np.abs(Y - Z))
    assert err < 1e-9, f"T1 failed: {err}"
    print(f"T1 equivalence: max abs diff = {err:.3e} PASS")




def test_pythagoras(obs):
    X = X_TRUE.reshape(12)
    Xhat = fit(obs, B_FREE)["X"].reshape(12)
    Z = P @ Xhat
    lhs = np.sum((Z - X)**2) + np.sum((Xhat - Z)**2)
    rhs = np.sum((Xhat - X)**2)
    err = abs(lhs - rhs) / max(rhs, np.finfo(float).tiny)
    assert err < 1e-9, f"T2 failed: {err}"
    print(f"T2 Pythagoras: relative error = {err:.3e} PASS")
def test_occlusion(obs):
    missing = [o for o in obs if o[0] != 3]
    single = missing + [next(o for o in obs if o[0] == 3)]
    results = []
    for name, data in [("missing", missing), ("single ray", single)]:
        r = solve(data)
        rank = fit(data, B_FREE)["rank"]
        err = np.linalg.norm(r["X"][3] - X_TRUE[3])
        assert rank < 12, f"T3 {name}: rank={rank}"
        assert r["model"] == "parallelogram", f"T3 {name}: {r['model']}"
        assert err < 0.03, f"T3 {name}: X4 error={err:.4f} m"
        results.append(f"{name}: rank={rank}, X4 error={100*err:.3f} cm")
    print("T3 occlusion: " + "; ".join(results) + " PASS")




def monte_carlo(n=2000):
    X_bad = X_TRUE.copy()
    X_bad[3, 0] += 0.16
    conditions = [("a: parallelogram", X_TRUE, False),
                  ("b: non-parallelogram", X_bad, False),
                  ("c: mixed distances", X_TRUE, True)]
    names = ["free", "ortho", "weighted(ChatGPT)", "hard", "auto"]
    print(f"T4 Monte Carlo: {n} trials per condition, 5 cameras")
    print(f"{'Condition':24s} {'Method':20s} {'Corner RMSE':>12s} "
          f"{'Width RMSE':>12s} {'Free %':>8s} {'Coverage %':>11s}")
    print("-" * 92)


    for condition, X, mixed in conditions:
        corner_sq = np.zeros(len(names))
        width_sq = np.zeros(len(names))
        n_free = covered = 0
        for _ in range(n):
            obs = scene(X, mixed=mixed)
            par0 = fit(obs, B_PAR)["X"]
            w = depth_weights(obs, par0)
            free = fit(obs, B_FREE, w=w)["X"]
            ortho = (P @ free.reshape(12)).reshape(4, 3)
            hard = fit(obs, B_PAR, w=w)["X"]
            auto = solve(obs)
            estimates = [free, ortho, par0, hard, auto["X"]]
            for j, Y in enumerate(estimates):
                # Euclidean squared error averaged over the four corners.
                corner_sq[j] += np.mean(np.sum((Y - X)**2, axis=1))
                width_sq[j] += (width(Y) - 1.2)**2
            n_free += int(auto["model"] == "free")
            covered += int(abs(auto["width"] - 1.2) < 1.96 * auto["width_sd"])


        cr = 100 * np.sqrt(corner_sq / n)
        wr = 100 * np.sqrt(width_sq / n)
        for j, name in enumerate(names):
            extra = (f"{100*n_free/n:8.2f} {100*covered/n:11.2f}"
                     if name == "auto" else f"{'-':>8s} {'-':>11s}")
            print(f"{condition:24s} {name:20s} {cr[j]:9.4f} cm "
                  f"{wr[j]:9.4f} cm {extra}")
        assert cr[4] <= 1.25 * min(cr[0], cr[3]), (
            f"T4 {condition}: auto={cr[4]:.4f}, "
            f"free={cr[0]:.4f}, hard={cr[3]:.4f} cm")




if __name__ == "__main__":
    obs = scene()
    test_equivalence(obs)
    test_pythagoras(obs)
    test_occlusion(obs)
    monte_carlo()
    print("ALL CHECKS PASSED")
