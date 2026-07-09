"""Unit tests for the amortized-subspace method.

Runs WITHOUT torch (numpy reproductions of the core math). The torch tests are
guarded and skipped automatically on machines without torch (i.e. this sandbox);
they run on the GPU/Colab machine.

Run:  python3 tests/test_subspace.py
"""
import numpy as np


# ---- numpy reproductions of the exact hand-checked examples from the guide ----
def subspace_residual_np(x, mu, U):
    xc = x - mu
    proj = (xc @ U) @ U.T
    return ((xc - proj) ** 2).sum(-1)


def test_hand_check_scores_0_9_18():
    """Guide's 3-D example: u=[.707,.707,0], mu=0.
    normal [1.5,1.5,0] -> 0 ; z-bump [1.5,1.5,3] -> 9 ; orthogonal [3,-3,0] -> 18."""
    mu = np.zeros(3)
    U = np.array([[1.0, 1.0, 0.0]]).T / np.sqrt(2)   # [3,1]
    x = np.array([[1.5, 1.5, 0.0], [1.5, 1.5, 3.0], [3.0, -3.0, 0.0]])
    s = subspace_residual_np(x, mu, U)
    assert abs(s[0] - 0.0) < 1e-9, s
    assert abs(s[1] - 9.0) < 1e-6, s
    assert abs(s[2] - 18.0) < 1e-6, s
    print("PASS hand-check scores 0/9/18 ->", np.round(s, 4))


def test_permutation_invariance():
    """mean/var pooling (Model 2) must be invariant to support order."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((17, 32))
    stat = lambda M: np.concatenate([M.mean(0), M.var(0)])
    z1 = stat(X)
    z2 = stat(X[rng.permutation(17)])
    assert np.allclose(z1, z2), "pooling not permutation-invariant"
    print("PASS permutation invariance (max diff %.2e)" % np.abs(z1 - z2).max())


def test_amortized_beats_pca_lowshot():
    """Sanity: on shared-structure world at K=1, amortized B must beat PCA A."""
    import importlib.util, os
    p = os.path.join(os.path.dirname(__file__), "..", "src", "experiments", "sim_subspace.py")
    spec = importlib.util.spec_from_file_location("sim", os.path.abspath(p))
    sim = importlib.util.module_from_spec(spec); spec.loader.exec_module(sim)
    r = sim.run(Ks=(1,), seeds=range(4), share=0.85, r=8)
    v = r["per_K"][1]
    assert v["B_auroc_mean"] > v["A_auroc_mean"] + 0.05, v
    print("PASS amortized>PCA at K=1: A=%.3f B=%.3f" % (v["A_auroc_mean"], v["B_auroc_mean"]))


def test_torch_identity_init():
    """Guarded: SubspacePredictor starts at U=base_U (dU=0). Skips if no torch."""
    try:
        import torch, importlib.util, os
    except Exception:
        print("SKIP torch identity-init (torch not installed)")
        return
    p = os.path.join(os.path.dirname(__file__), "..", "src", "models", "subspace.py")
    spec = importlib.util.spec_from_file_location("subspace", os.path.abspath(p))
    sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
    m = sub.SubspacePredictor(z_dim=16, feat_dim=32, rank=4)
    z = torch.randn(16)
    dU = m.basis_head(z)
    assert torch.allclose(dU, torch.zeros_like(dU)), "basis_head not zero-init"
    print("PASS torch identity init (dU==0)")


if __name__ == "__main__":
    test_hand_check_scores_0_9_18()
    test_permutation_invariance()
    test_amortized_beats_pca_lowshot()
    test_torch_identity_init()
    print("\nAll runnable tests passed.")
