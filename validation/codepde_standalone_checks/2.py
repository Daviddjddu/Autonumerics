import math
from dataclasses import dataclass
from typing import Dict, Union, Optional

import numpy as np

# -----------------------------
# periodic finite differences
# -----------------------------
def ddx_periodic(u: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(u, -1, axis=-1) - np.roll(u, 1, axis=-1)) / (2.0 * dx)

def dxx_periodic(u: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(u, -1, axis=-1) - 2.0 * u + np.roll(u, 1, axis=-1)) / (dx * dx)

# -----------------------------
# config
# -----------------------------
@dataclass(frozen=True)
class Burgers1DConfig:
    nu: float = 0.01
    x0: float = 0.0
    x1: float = 1.0
    t_end: float = 1.0
    cfl_adv: float = 0.25
    cfl_diff: float = 0.25
    max_substeps: int = 200

# -----------------------------
# your solver (same method)
# -----------------------------
def solve_burgers_1d_batch(
    u0: np.ndarray,   # [B, N]
    T: int,
    cfg: Burgers1DConfig
) -> Dict[str, Union[np.ndarray, float]]:
    """
    u_t + (u^2/2)_x = nu u_xx, periodic, forward Euler + central differences.
    """
    assert u0.ndim == 2, "u0 must be [batch, N]"
    B, N = u0.shape
    dx = (cfg.x1 - cfg.x0) / N
    x = np.linspace(cfg.x0, cfg.x1, N, endpoint=False)

    t = np.linspace(0.0, cfg.t_end, T + 1)
    dt_out = cfg.t_end / T

    u_hist = np.empty((B, T + 1, N), dtype=float)
    u = u0.astype(float).copy()
    u_hist[:, 0, :] = u

    for n in range(T):
        umax = float(np.max(np.abs(u)))
        dt_adv = cfg.cfl_adv * dx / max(umax, 1e-12)
        dt_diff = cfg.cfl_diff * dx * dx / max(cfg.nu, 1e-12)
        dt_stable = min(dt_adv, dt_diff)

        nsub = max(1, int(math.ceil(dt_out / dt_stable)))
        nsub = min(nsub, cfg.max_substeps)
        dt = dt_out / nsub

        for _ in range(nsub):
            flux = 0.5 * u * u
            dflux_dx = ddx_periodic(flux, dx)
            uxx = dxx_periodic(u, dx)
            u = u - dt * dflux_dx + dt * cfg.nu * uxx

        u_hist[:, n + 1, :] = u

    return {"u": u_hist, "x": x, "t": t, "dt_out": dt_out}

def compute_rmse_metrics(u_pred: np.ndarray, u_gt: np.ndarray) -> dict:
    """
    u_pred, u_gt shape: (T+1, N)
    Returns exact RMSE and relative RMSE
    for trajectory and final time.
    """
    if u_pred.shape != u_gt.shape:
        raise ValueError(f"Shape mismatch: {u_pred.shape} vs {u_gt.shape}")

    diff = u_pred - u_gt

    # ---------- Exact RMSE ----------
    rmse_traj = float(np.sqrt(np.mean(diff**2)))
    rmse_final = float(np.sqrt(np.mean(diff[-1]**2)))

    # ---------- Relative RMSE ----------
    rel_rmse_traj = float(
        np.linalg.norm(diff.reshape(-1), 2) /
        max(np.linalg.norm(u_gt.reshape(-1), 2), 1e-14)
    )

    rel_rmse_final = float(
        np.linalg.norm(diff[-1], 2) /
        max(np.linalg.norm(u_gt[-1], 2), 1e-14)
    )

    return {
        "rmse_traj": rmse_traj,
        "rmse_final": rmse_final,
        "rel_rmse_traj": rel_rmse_traj,
        "rel_rmse_final": rel_rmse_final,
    }


# -----------------------------
# NEW: compare solver vs ground truth
# -----------------------------
def run_burgers_with_ground_truth(
    u_gt_path="u_batch0_burgers.npy",
    u0_path="u_batch0_time0_burgers.npy",
    cfg=None,
):
    if cfg is None:
        cfg = Burgers1DConfig()

    # ---------- load ground truth ----------
    u_gt = np.load(u_gt_path).astype(float)
    Tp1, N = u_gt.shape
    T = Tp1 - 1

    # ---------- load initial condition ----------
    u0 = np.load(u0_path).astype(float)
    u0 = u0[None, :]  # batch dim

    # ---------- run solver ----------
    out = solve_burgers_1d_batch(u0=u0, T=T, cfg=cfg)
    u_pred = out["u"][0]  # (T+1, N)

    # ---------- compute RMSE ----------
    metrics = compute_rmse_metrics(u_pred, u_gt)

    return {
        "x": out["x"],
        "t": out["t"],
        "u_pred": u_pred,
        "u_gt": u_gt,
        "metrics": metrics,
    }

# Example usage
if __name__ == "__main__":
    cfg = Burgers1DConfig(nu=0.01)

    result = run_burgers_with_ground_truth(
        u_gt_path="u_batch0_burgers.npy",
        u0_path="u_batch0_time0_burgers.npy",
        cfg=cfg,
    )

    print(result["metrics"])

