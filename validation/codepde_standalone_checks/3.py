import numpy as np
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class DiffReact1DConfig:
    nu: float = 0.5
    rho: float = 1.0
    x0: float = 0.0
    x1: float = 1.0
    t_end: float = 1.0


def solve_diffreact_1d_imex_fft(u0: np.ndarray, T: int, cfg: DiffReact1DConfig) -> np.ndarray:
    """
    IMEX Euler:
      u^{n+1} = (I - dt*nu*Dxx)^{-1} (u^n + dt * rho*u^n*(1-u^n))
    Periodic BC, inversion done in Fourier space.
    """
    assert u0.ndim == 2
    B, N = u0.shape

    L = cfg.x1 - cfg.x0
    dt = cfg.t_end / T

    k = 2.0 * np.pi * np.fft.fftfreq(N, d=L / N)
    k2 = k * k
    denom = 1.0 + dt * cfg.nu * k2

    u_hist = np.empty((B, T + 1, N), dtype=float)
    u = u0.astype(float).copy()
    u_hist[:, 0, :] = u

    for n in range(T):
        reaction = cfg.rho * u * (1.0 - u)
        rhs = u + dt * reaction
        rhs_hat = np.fft.fft(rhs, axis=-1)
        u_hat = rhs_hat / denom
        u = np.fft.ifft(u_hat, axis=-1).real
        u_hist[:, n + 1, :] = u

    return u_hist


def diffreact_rmse_from_ground_truth_imex(
        gt_path: str = "u_batch0_reaction.npy",
        cfg: DiffReact1DConfig = DiffReact1DConfig(),
) -> Dict[str, float]:
    """
    Computes global (trajectory-wide) and final-step error metrics.
    """
    u_gt = np.load(gt_path).astype(float)  # (Tp1, N)
    Tp1, N = u_gt.shape
    T = Tp1 - 1

    u0 = u_gt[0][None, :]  # (1, N)
    u_pred = solve_diffreact_1d_imex_fft(u0, T, cfg)[0]  # (Tp1, N)

    diff = u_pred - u_gt

    # --- Global Metrics (Across all time steps) ---
    rmse_global = float(np.sqrt(np.mean(diff ** 2)))
    rel_rmse_global = float(
        np.linalg.norm(diff) / max(np.linalg.norm(u_gt), 1e-14)
    )

    # --- Final Metrics (Last time step only) ---
    rmse_final = float(np.sqrt(np.mean(diff[-1] ** 2)))
    rel_rmse_final = float(
        np.linalg.norm(diff[-1]) / max(np.linalg.norm(u_gt[-1]), 1e-14)
    )

    return {
        "rmse_global": rmse_global,
        "rel_rmse_global": rel_rmse_global,
        "rmse_final": rmse_final,
        "rel_rmse_final": rel_rmse_final,
    }


if __name__ == "__main__":
    metrics = diffreact_rmse_from_ground_truth_imex("u_batch0_reaction.npy")

    print("Diffusion-Reaction IMEX Results:")
    for key, value in metrics.items():
        print(f"  {key:15s}: {value:.6e}")

