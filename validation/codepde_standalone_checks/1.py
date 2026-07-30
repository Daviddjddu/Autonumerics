import math
from dataclasses import dataclass
from typing import Dict, Union

import numpy as np


Array = np.ndarray


@dataclass
class Advection1DConfig:
    beta: float = 0.1
    x0: float = 0.0
    x1: float = 1.0
    t_end: float = 2.0
    cfl: float = 0.4
    max_substeps: int = 50


def ddx_periodic_central(u: Array, dx: float) -> Array:
    """Central difference with periodic BC: u_x ≈ (u_{i+1}-u_{i-1})/(2dx)."""
    return (np.roll(u, -1, axis=-1) - np.roll(u, 1, axis=-1)) / (2.0 * dx)


def rmse(a: Array, b: Array) -> float:
    """Global RMSE over all entries."""
    diff = a - b
    return float(np.sqrt(np.mean(diff * diff)))


def relative_residual_time_dependent(u_hist: Array, dt_out: float, dx: float, beta: float) -> float:
    """
    Relative residual for advection on OUTPUT frames:
      r = u_t + beta u_x
    using forward difference in time and central diff in space (periodic),
    evaluated at frames n=0..T-1.
    """
    # u_n: [B, T, N], u_{n+1}: [B, T, N]
    u_n = u_hist[:, :-1, :]
    u_np1 = u_hist[:, 1:, :]

    ut = (u_np1 - u_n) / dt_out
    ux = ddx_periodic_central(u_n, dx)
    r = ut + beta * ux

    abs_l2 = float(np.sqrt(np.mean(r * r)))

    # A reasonable scale for "relative" residual: magnitude of terms in PDE
    scale = np.abs(ut) + np.abs(beta * ux)
    denom = float(np.sqrt(np.mean(scale * scale)) + 1e-30)

    return abs_l2 / denom


def solve_advection_1d_batch(u0: Array, T: int, cfg: Advection1DConfig) -> Dict[str, Union[Array, float]]:
    """
    Solve u_t + beta u_x = 0 with periodic BC on [x0,x1), forward Euler + central difference.

    Inputs:
      u0: [B, N]
      T: number of output steps (solution has T+1 frames including initial)

    Outputs:
      dict with:
        "u": [B, T+1, N]
        "x": [N]
        "t": [T+1]
        "rmse_exact": scalar (exact shift using u0)
        "relative_residual": scalar (PDE residual-based on output frames)
        "dt_out": scalar
        "dt_internal": scalar
        "nsub": int
    """
    assert u0.ndim == 2, "u0 must be [batch, N]"
    B, N = u0.shape

    # grid
    L = cfg.x1 - cfg.x0
    x = np.linspace(cfg.x0, cfg.x1, N, endpoint=False)
    dx = L / N

    # output times
    t = np.linspace(0.0, cfg.t_end, T + 1)
    dt_out = cfg.t_end / T

    # internal dt for (attempted) stability
    dt_stable = cfg.cfl * dx / max(abs(cfg.beta), 1e-12)
    nsub = max(1, int(math.ceil(dt_out / dt_stable)))
    nsub = min(nsub, cfg.max_substeps)
    dt = dt_out / nsub

    # storage
    u_hist = np.empty((B, T + 1, N), dtype=np.float64)
    u = u0.astype(np.float64).copy()
    u_hist[:, 0, :] = u

    # time marching
    for n in range(T):
        for _ in range(nsub):
            ux = ddx_periodic_central(u, dx)
            u = u - dt * cfg.beta * ux
        u_hist[:, n + 1, :] = u

    # "exact" solution by shifting discrete u0 with periodic linear interpolation
    def exact_shift(u0_in: Array, tt: float) -> Array:
        # shift in grid units
        s = (cfg.beta * tt) / dx
        i0 = int(np.floor(s))
        a = float(s - i0)  # fractional part
        u_left = np.roll(u0_in, i0, axis=-1)
        u_right = np.roll(u0_in, i0 + 1, axis=-1)
        return (1.0 - a) * u_left + a * u_right

    u_exact = np.empty_like(u_hist)
    for k, tt in enumerate(t):
        u_exact[:, k, :] = exact_shift(u0.astype(np.float64), float(tt))

    rmse_exact_val = rmse(u_hist, u_exact)

    rel_resid_val = relative_residual_time_dependent(
        u_hist=u_hist, dt_out=dt_out, dx=dx, beta=cfg.beta
    )
    # Calculate final step metrics
    rmse_final_val = rmse(u_hist[:, -1, :], u_exact[:, -1, :])
    norm_exact_final = np.sqrt(np.mean(u_exact[:, -1, :] ** 2))
    rel_rmse_final_val = rmse_final_val / (norm_exact_final + 1e-30)

    return {
        "u": u_hist,
        "x": x,
        "t": t,
        "rmse_exact": rmse_exact_val,
        "rmse_final": rmse_final_val,  # Add this
        "relative_rmse_final": rel_rmse_final_val,  # Add this
        "relative_residual": rel_resid_val,
        "dt_out": float(dt_out),
        "dt_internal": float(dt),
        "nsub": int(nsub),
    }


if __name__ == "__main__":
    # 1) Load your initial condition (shape (1024,))
    u0_1d = np.load("u_batch0_time0_advection.npy")
    if u0_1d.ndim != 1:
        raise ValueError(f"Expected u0 to be 1D of shape (1024,), got {u0_1d.shape}")

    # 2) Make it a batch: (1, 1024)
    u0 = u0_1d[None, :]

    # 3) Total frames = 202 => T = 201 steps
    total_frames = 202
    T = total_frames - 1  # 201

    cfg = Advection1DConfig(beta=0.1, x0=0.0, x1=1.0, t_end=2.0, cfl=0.8, max_substeps=50)

    out = solve_advection_1d_batch(u0=u0, T=T, cfg=cfg)

    print("u shape:", out["u"].shape)          # (1, 202, 1024)
    print("t shape:", out["t"].shape)          # (202,)
    print("x shape:", out["x"].shape)          # (1024,)
    print("dt_out:", out["dt_out"], "nsub:", out["nsub"], "dt_internal:", out["dt_internal"])
    print("rmse_exact:", out["rmse_exact"])
    print("relative_residual:", out["relative_residual"])
    print("rmse_final:", out["rmse_final"])
    print("relative_rmse_final:", out["relative_rmse_final"])

    # Optional: save the full trajectory
    # np.save("fd_advection_solution_u.npy", out["u"])
