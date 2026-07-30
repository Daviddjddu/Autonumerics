import math
import numpy as np
from dataclasses import dataclass
from typing import Dict, Tuple


# =============================
# weighted L2 norm helper
# =============================
def l2_norm_weighted(arr: np.ndarray, weight: float) -> float:
    # sqrt( sum |arr|^2 * weight )
    return float(np.sqrt(np.sum(arr * arr) * weight))


# =============================
# Darcy config (UNCHANGED)
# =============================
@dataclass(frozen=True)
class Darcy2DConfig:
    x0: float = 0.0
    x1: float = 1.0
    cg_maxiter: int = 2000
    cg_tol: float = 1e-8


# =============================
# Operator A(u) = -div(a grad u) with Dirichlet u=0 on boundary
# (UNCHANGED method)
# =============================
def apply_darcy_A(u: np.ndarray, a: np.ndarray, dx: float) -> np.ndarray:
    """
    Apply A(u) = -div( a grad u ) with Dirichlet u=0 on boundary.
    u, a are [N,N] arrays. Central differences with face-averaged a.
    """
    N = u.shape[0]
    assert u.shape == (N, N) and a.shape == (N, N)

    # Enforce Dirichlet boundary in operator application
    uu = u.copy()
    uu[0, :] = 0.0
    uu[-1, :] = 0.0
    uu[:, 0] = 0.0
    uu[:, -1] = 0.0

    # Face coefficients (arithmetic averages)
    axp = 0.5 * (a[1:, :] + a[:-1, :])   # (N-1,N) faces between i and i+1
    ayp = 0.5 * (a[:, 1:] + a[:, :-1])   # (N,N-1) faces between j and j+1

    # Fluxes in x: F_{i+1/2,j} = a_{i+1/2,j} * (u_{i+1,j} - u_{i,j})/dx
    Fx = axp * (uu[1:, :] - uu[:-1, :]) / dx          # (N-1,N)

    # Fluxes in y: G_{i,j+1/2} = a_{i,j+1/2} * (u_{i,j+1} - u_{i,j})/dx
    Fy = ayp * (uu[:, 1:] - uu[:, :-1]) / dx          # (N,N-1)

    # Divergence
    div = np.zeros((N, N), dtype=float)
    div[1:-1, :] += (Fx[1:, :] - Fx[:-1, :]) / dx
    div[:, 1:-1] += (Fy[:, 1:] - Fy[:, :-1]) / dx

    Au = -div

    # Boundary rows/cols consistent with Dirichlet clamp
    Au[0, :] = uu[0, :]
    Au[-1, :] = uu[-1, :]
    Au[:, 0] = uu[:, 0]
    Au[:, -1] = uu[:, -1]
    return Au


# =============================
# Conjugate Gradient solver (UNCHANGED method)
# =============================
def cg_solve_darcy(
    u0: np.ndarray, a: np.ndarray, f: np.ndarray, dx: float, cfg: Darcy2DConfig
) -> Tuple[np.ndarray, int, float]:
    """
    Solve A u = f with Dirichlet boundary u=0 using CG.
    """
    N = a.shape[0]
    u = u0.copy()

    # Enforce boundary
    u[0, :] = 0.0
    u[-1, :] = 0.0
    u[:, 0] = 0.0
    u[:, -1] = 0.0

    def A(v):
        return apply_darcy_A(v, a, dx)

    r = f - A(u)
    r[0, :] = 0.0
    r[-1, :] = 0.0
    r[:, 0] = 0.0
    r[:, -1] = 0.0

    p = r.copy()
    rs_old = float(np.sum(r * r))
    if rs_old == 0.0:
        return u, 0, 0.0

    it = 0
    for it in range(cfg.cg_maxiter):
        Ap = A(p)
        denom = float(np.sum(p * Ap))
        if abs(denom) < 1e-30:
            break
        alpha = rs_old / denom

        u = u + alpha * p
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0

        r = r - alpha * Ap
        r[0, :] = 0.0
        r[-1, :] = 0.0
        r[:, 0] = 0.0
        r[:, -1] = 0.0

        rs_new = float(np.sum(r * r))
        if math.sqrt(rs_new) < cfg.cg_tol:
            return u, it + 1, math.sqrt(rs_new)

        p = r + (rs_new / rs_old) * p
        rs_old = rs_new

    return u, it + 1, math.sqrt(rs_old)


# =============================
# Batch Darcy solver (UNCHANGED method/params)
# =============================
def solve_darcy_2d_batch(a_batch: np.ndarray, cfg: Darcy2DConfig) -> Dict[str, np.ndarray | float]:
    """
    Solve -div(a grad u)=1 on (0,1)^2 with u=0 on boundary.
    a_batch: [B, N, N]
    """
    assert a_batch.ndim == 3, "a_batch must be [batch, N, N]"
    B, N, N2 = a_batch.shape
    assert N == N2

    # IMPORTANT: grid includes boundary nodes (matches the picture)
    dx = (cfg.x1 - cfg.x0) / (N - 1)

    # RHS: 1 on interior, 0 on boundary
    f = np.ones((N, N), dtype=float)
    f[0, :] = 0.0
    f[-1, :] = 0.0
    f[:, 0] = 0.0
    f[:, -1] = 0.0

    u_batch = np.zeros((B, N, N), dtype=float)
    iters = []
    final_rnorm = []

    for b in range(B):
        a = a_batch[b].astype(float)
        u0 = np.zeros((N, N), dtype=float)
        u, it, rnorm = cg_solve_darcy(u0, a, f, dx, cfg)
        u_batch[b] = u
        iters.append(it)
        final_rnorm.append(rnorm)

    # relative residual of PDE discretization: ||Au - f|| / ||f||
    weight = dx * dx
    num = 0.0
    den = 0.0
    for b in range(B):
        Au = apply_darcy_A(u_batch[b], a_batch[b], dx)
        res = Au - f
        num += l2_norm_weighted(res, weight)
        den += l2_norm_weighted(f, weight)

    return {
        "u": u_batch,
        "relative_residual": float(num / (den + 1e-12)),
        "cg_iters_mean": float(np.mean(iters)),
        "cg_final_rnorm_mean": float(np.mean(final_rnorm)),
    }


# =============================
# Burgers/Reaction-style: compute 4 named values vs ground truth
# using u_batch0_Darcy.npy (grid follows data shape)
# =============================
def darcy_metrics_from_u_batch0(
    u_path: str = "u_batch0_Darcy.npy",
    cfg: Darcy2DConfig = Darcy2DConfig(),
) -> Dict[str, float]:
    """
    Expects u_batch0_Darcy.npy to store BOTH coefficient and solution on the same 128x128 grid.
    We assume the saved array is (N, N, 2) with channels:
      channel 0: a(x)   (coefficient / permeability-related)
      channel 1: u(x)   (ground-truth solution)

    Returns ONLY:
      {
        "rmse_traj": ...,
        "rmse_final": ...,
        "rel_rmse_traj": ...,
        "rel_rmse_final": ...
      }

    Note: Darcy is static (no time), so traj == final by design.
    """
    data = np.load(u_path).astype(float)

    if data.ndim != 3 or data.shape[-1] != 2:
        raise ValueError(f"Expected shape (N, N, 2). Got {data.shape}")

    N, N2, C = data.shape
    if N != N2:
        raise ValueError(f"Expected square grid (N,N,2). Got {data.shape}")

    a = data[:, :, 0]      # (N, N)
    u_gt = data[:, :, 1]   # (N, N)

    # run solver for batch=1
    out = solve_darcy_2d_batch(a[None, :, :], cfg)
    u_pred = out["u"][0]   # (N, N)

    if not np.isfinite(u_pred).all():
        raise RuntimeError("Darcy solver produced NaN/Inf; cannot compute RMSE metrics.")

    diff = u_pred - u_gt

    # exact RMSE (static => traj==final)
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    # relative RMSE (L2/L2, static => traj==final)
    rel_rmse = float(
        np.linalg.norm(diff.reshape(-1), 2) /
        max(np.linalg.norm(u_gt.reshape(-1), 2), 1e-14)
    )

    return {
        "rmse_traj": rmse,
        "rmse_final": rmse,
        "rel_rmse_traj": rel_rmse,
        "rel_rmse_final": rel_rmse,
    }


# =============================
# run
# =============================
if __name__ == "__main__":
    metrics = darcy_metrics_from_u_batch0("u_batch0_Darcy.npy")
    print(metrics)
