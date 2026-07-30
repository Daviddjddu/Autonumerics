import math
import numpy as np
from dataclasses import dataclass
from typing import Dict


# =============================
# periodic first derivative
# =============================
def ddx_periodic(u: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(u, -1, axis=-1) - np.roll(u, 1, axis=-1)) / (2.0 * dx)


# =============================
# config (UNCHANGED values)
# =============================
@dataclass(frozen=True)
class CNS1DConfig:
    gamma: float = 5.0 / 3.0
    eta: float = 0.1
    zeta: float = 0.1
    x0: float = -1.0
    x1: float = 1.0
    t_end: float = 1.0
    cfl_hyp: float = 0.2
    cfl_diff: float = 0.2
    max_substeps: int = 500
    rho_floor: float = 1e-6
    p_floor: float = 1e-6


# =============================
# solver (same method/params as your snippet)
# =============================
def solve_cns_1d_batch(
    rho0: np.ndarray, v0: np.ndarray, p0: np.ndarray, T: int, cfg: CNS1DConfig
) -> Dict[str, np.ndarray | float]:
    assert rho0.shape == v0.shape == p0.shape
    assert rho0.ndim == 2, "rho0, v0, p0 must be [batch, N]"
    B, N = rho0.shape
    L = cfg.x1 - cfg.x0
    dx = L / N
    x = np.linspace(cfg.x0, cfg.x1, N, endpoint=False)

    t = np.linspace(0.0, cfg.t_end, T + 1)
    dt_out = cfg.t_end / T

    mu_eff = cfg.zeta + (4.0 / 3.0) * cfg.eta

    rho = np.maximum(rho0.astype(float), cfg.rho_floor)
    v = v0.astype(float).copy()
    p = np.maximum(p0.astype(float), cfg.p_floor)
    m = rho * v
    E = p / (cfg.gamma - 1.0) + 0.5 * rho * v * v

    rho_hist = np.empty((B, T + 1, N), dtype=float)
    v_hist = np.empty((B, T + 1, N), dtype=float)
    p_hist = np.empty((B, T + 1, N), dtype=float)
    rho_hist[:, 0, :] = rho
    v_hist[:, 0, :] = v
    p_hist[:, 0, :] = p

    for n in range(T):
        v = m / np.maximum(rho, cfg.rho_floor)
        c = np.sqrt(cfg.gamma * np.maximum(p, cfg.p_floor) / np.maximum(rho, cfg.rho_floor))
        max_speed = float(np.max(np.abs(v) + c))
        dt_hyp = cfg.cfl_hyp * dx / max(max_speed, 1e-12)

        rho_min = float(np.min(np.maximum(rho, cfg.rho_floor)))
        dt_visc = cfg.cfl_diff * dx * dx * rho_min / max(mu_eff, 1e-12)

        dt_stable = min(dt_hyp, dt_visc)
        nsub = max(1, int(math.ceil(dt_out / dt_stable)))
        nsub = min(nsub, cfg.max_substeps)
        dt = dt_out / nsub

        for _ in range(nsub):
            v = m / np.maximum(rho, cfg.rho_floor)
            p = np.maximum((cfg.gamma - 1.0) * (E - 0.5 * rho * v * v), cfg.p_floor)

            vx = ddx_periodic(v, dx)
            sigma = mu_eff * vx
            sigmax = ddx_periodic(sigma, dx)

            Frho = m
            Fm = m * v + p
            FE = (E + p) * v - v * sigma

            rho = rho - dt * ddx_periodic(Frho, dx)
            m = m - dt * ddx_periodic(Fm, dx) + dt * sigmax
            E = E - dt * ddx_periodic(FE, dx)

            rho = np.maximum(rho, cfg.rho_floor)
            v = m / np.maximum(rho, cfg.rho_floor)
            p = np.maximum((cfg.gamma - 1.0) * (E - 0.5 * rho * v * v), cfg.p_floor)
            E = p / (cfg.gamma - 1.0) + 0.5 * rho * v * v

        v = m / np.maximum(rho, cfg.rho_floor)
        p = np.maximum((cfg.gamma - 1.0) * (E - 0.5 * rho * v * v), cfg.p_floor)

        rho_hist[:, n + 1, :] = rho
        v_hist[:, n + 1, :] = v
        p_hist[:, n + 1, :] = p

    return {
        "x": x,
        "t": t,
        "velocity": v_hist,
        "density": rho_hist,
        "pressure": p_hist,
    }


# =============================
# compute 4 named metrics vs ground truth
# =============================
def cns_metrics_from_ground_truth(
    gt_path: str = "u_batch0_CFD.npy",
    cfg: CNS1DConfig = CNS1DConfig(),
) -> Dict[str, float]:
    """
    Ground truth file: u_batch0_CFD.npy with shape (T+1, N, 3)
    channel order: [density, Vx, pressure]

    Returns ONLY:
      {
        "rmse_traj": ...,
        "rmse_final": ...,
        "rel_rmse_traj": ...,
        "rel_rmse_final": ...
      }
    """
    u_gt = np.load(gt_path).astype(float)
    if u_gt.ndim != 3 or u_gt.shape[-1] != 3:
        raise ValueError(f"Expected (T+1, N, 3). Got {u_gt.shape}")

    Tp1, N, _ = u_gt.shape
    T = Tp1 - 1  # includes initial snapshot

    # initial condition from ground truth
    rho0 = u_gt[0, :, 0][None, :]
    v0   = u_gt[0, :, 1][None, :]
    p0   = u_gt[0, :, 2][None, :]

    out = solve_cns_1d_batch(rho0=rho0, v0=v0, p0=p0, T=T, cfg=cfg)

    rho_pred = out["density"][0]    # (T+1, N)
    v_pred   = out["velocity"][0]
    p_pred   = out["pressure"][0]

    u_pred = np.stack([rho_pred, v_pred, p_pred], axis=-1)  # (T+1, N, 3)

    if u_pred.shape != u_gt.shape:
        raise ValueError(f"Shape mismatch: pred {u_pred.shape} vs gt {u_gt.shape}")

    if not np.isfinite(u_pred).all():
        raise RuntimeError("Solver produced NaN/Inf; cannot compute RMSE metrics.")

    diff = u_pred - u_gt

    rmse_traj = float(np.sqrt(np.mean(diff ** 2)))
    rmse_final = float(np.sqrt(np.mean(diff[-1] ** 2)))

    rel_rmse_traj = float(
        np.linalg.norm(diff.reshape(-1), 2) /
        max(np.linalg.norm(u_gt.reshape(-1), 2), 1e-14)
    )
    rel_rmse_final = float(
        np.linalg.norm(diff[-1].reshape(-1), 2) /
        max(np.linalg.norm(u_gt[-1].reshape(-1), 2), 1e-14)
    )

    return {
        "rmse_traj": rmse_traj,
        "rmse_final": rmse_final,
        "rel_rmse_traj": rel_rmse_traj,
        "rel_rmse_final": rel_rmse_final,
    }


# =============================
# run
# =============================
if __name__ == "__main__":
    metrics = cns_metrics_from_ground_truth("u_batch0_CFD.npy")
    print(metrics)
