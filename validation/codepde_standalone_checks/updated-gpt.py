#!/usr/bin/env python3
from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np

# ----------------------------
# Utilities: FD operators
# ----------------------------
def ddx_periodic(u: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(u, -1, axis=-1) - np.roll(u, 1, axis=-1)) / (2.0 * dx)

def dxx_periodic(u: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(u, -1, axis=-1) - 2.0 * u + np.roll(u, 1, axis=-1)) / (dx * dx)

def rms(arr: np.ndarray) -> float:
    return float(np.sqrt(np.mean(arr * arr)))

def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return rms(a - b)

def rel_residual_rmse_like(res: np.ndarray, rhs: np.ndarray, eps: float = 1e-12) -> float:
    """
    RMSE-like relative residual:
      RelRes = RMS(residual) / (RMS(rhs) + eps)
    residual and rhs should have the same shape (e.g. [B,T,N] or [B,T,C,N]).
    """
    return float(rms(res) / (rms(rhs) + eps))

# ----------------------------
# (1) 1D Advection
# ----------------------------
@dataclass(frozen=True)
class Advection1DConfig:
    beta: float = 0.1
    x0: float = 0.0
    x1: float = 1.0
    t_end: float = 2.0
    cfl: float = 0.4
    max_substeps: int = 50

def solve_advection_1d_batch(u0: np.ndarray, T: int, cfg: Advection1DConfig) -> Dict[str, np.ndarray | float]:
    assert u0.ndim == 2
    B, N = u0.shape
    x = np.linspace(cfg.x0, cfg.x1, N, endpoint=False)
    dx = (cfg.x1 - cfg.x0) / N

    t = np.linspace(0.0, cfg.t_end, T + 1)
    dt_out = cfg.t_end / T

    dt_stable = cfg.cfl * dx / max(abs(cfg.beta), 1e-12)
    nsub = max(1, int(math.ceil(dt_out / dt_stable)))
    nsub = min(nsub, cfg.max_substeps)
    dt = dt_out / nsub

    u_hist = np.empty((B, T + 1, N), dtype=float)
    u = u0.astype(float).copy()
    u_hist[:, 0, :] = u

    for n in range(T):
        for _ in range(nsub):
            u = u - dt * cfg.beta * ddx_periodic(u, dx)
        u_hist[:, n + 1, :] = u

    # Exact solution (periodic shift), using linear interpolation on the grid
    def exact_shift(u0_in: np.ndarray, tt: float) -> np.ndarray:
        shift = (cfg.beta * tt) / dx
        i0 = int(np.floor(shift))
        a = shift - i0
        u_left = np.roll(u0_in, i0, axis=-1)
        u_right = np.roll(u0_in, i0 + 1, axis=-1)
        return (1.0 - a) * u_left + a * u_right

    u_exact = np.empty_like(u_hist)
    for k, tt in enumerate(t):
        u_exact[:, k, :] = exact_shift(u0.astype(float), float(tt))

    rmse_exact = rmse(u_hist, u_exact)

    # RMSE-like relative residual:
    # PDE: u_t + beta u_x = 0  <=>  u_t = F(u) with F(u) = -beta u_x
    u_n = u_hist[:, :-1, :]
    u_np1 = u_hist[:, 1:, :]
    ut = (u_np1 - u_n) / dt_out
    F = -cfg.beta * ddx_periodic(u_n, dx)
    res = ut - F
    rel_resid = rel_residual_rmse_like(res, F)

    return {"u": u_hist, "x": x, "t": t, "rmse_exact": rmse_exact, "relative_residual": rel_resid}

# ----------------------------
# (2) 1D Viscous Burgers
# ----------------------------
@dataclass(frozen=True)
class Burgers1DConfig:
    nu: float = 0.01
    x0: float = 0.0
    x1: float = 1.0
    t_end: float = 1.0
    cfl_adv: float = 0.25
    cfl_diff: float = 0.25
    max_substeps: int = 200

def solve_burgers_1d_batch(u0: np.ndarray, T: int, cfg: Burgers1DConfig) -> Dict[str, np.ndarray | float]:
    assert u0.ndim == 2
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
            u = u - dt * ddx_periodic(flux, dx) + dt * cfg.nu * dxx_periodic(u, dx)

        u_hist[:, n + 1, :] = u

    # RMSE-like relative residual:
    # PDE: u_t + (u^2/2)_x = nu u_xx  <=>  u_t = F(u) where F = -d/dx(u^2/2) + nu u_xx
    u_n = u_hist[:, :-1, :]
    u_np1 = u_hist[:, 1:, :]
    ut = (u_np1 - u_n) / dt_out
    F = -ddx_periodic(0.5 * u_n * u_n, dx) + cfg.nu * dxx_periodic(u_n, dx)
    res = ut - F
    rel_resid = rel_residual_rmse_like(res, F)

    return {"u": u_hist, "x": x, "t": t, "relative_residual": rel_resid}

# ----------------------------
# (3) 1D Diffusion–Reaction
# ----------------------------
@dataclass(frozen=True)
class DiffReact1DConfig:
    nu: float = 0.5
    rho: float = 1.0
    x0: float = 0.0
    x1: float = 1.0
    t_end: float = 1.0
    cfl_diff: float = 0.2
    max_substeps: int = 400

def solve_diffreact_1d_batch(u0: np.ndarray, T: int, cfg: DiffReact1DConfig) -> Dict[str, np.ndarray | float]:
    assert u0.ndim == 2
    B, N = u0.shape
    dx = (cfg.x1 - cfg.x0) / N
    x = np.linspace(cfg.x0, cfg.x1, N, endpoint=False)

    t = np.linspace(0.0, cfg.t_end, T + 1)
    dt_out = cfg.t_end / T

    u_hist = np.empty((B, T + 1, N), dtype=float)
    u = u0.astype(float).copy()
    u_hist[:, 0, :] = u

    dt_stable = cfg.cfl_diff * dx * dx / max(cfg.nu, 1e-12)
    nsub = max(1, int(math.ceil(dt_out / dt_stable)))
    nsub = min(nsub, cfg.max_substeps)
    dt = dt_out / nsub

    for n in range(T):
        for _ in range(nsub):
            uxx = dxx_periodic(u, dx)
            reaction = cfg.rho * u * (1.0 - u)
            u = u + dt * (cfg.nu * uxx + reaction)
        u_hist[:, n + 1, :] = u

    # RMSE-like relative residual:
    # PDE: u_t - nu u_xx - rho u(1-u)=0  <=> u_t = F(u) = nu u_xx + rho u(1-u)
    u_n = u_hist[:, :-1, :]
    u_np1 = u_hist[:, 1:, :]
    ut = (u_np1 - u_n) / dt_out
    F = cfg.nu * dxx_periodic(u_n, dx) + cfg.rho * u_n * (1.0 - u_n)
    res = ut - F
    rel_resid = rel_residual_rmse_like(res, F)

    return {"u": u_hist, "x": x, "t": t, "relative_residual": rel_resid}

# ----------------------------
# (4) 1D Compressible Navier–Stokes (periodic)
# ----------------------------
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

def solve_cns_1d_batch(rho0: np.ndarray, v0: np.ndarray, p0: np.ndarray, T: int, cfg: CNS1DConfig) -> Dict[str, np.ndarray | float]:
    assert rho0.shape == v0.shape == p0.shape
    assert rho0.ndim == 2
    B, N = rho0.shape
    dx = (cfg.x1 - cfg.x0) / N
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

    # RMSE-like relative residual on the conservative form:
    # rho_t = RHS_rho = - (m)_x
    # m_t   = RHS_m   = - (m v + p)_x + (sigma)_x
    # E_t   = RHS_E   = - ( (E+p)v - v sigma )_x
    m_hist = rho_hist * v_hist
    E_hist = p_hist / (cfg.gamma - 1.0) + 0.5 * rho_hist * v_hist * v_hist

    rho_n, rho_np1 = rho_hist[:, :-1, :], rho_hist[:, 1:, :]
    m_n, m_np1 = m_hist[:, :-1, :], m_hist[:, 1:, :]
    E_n, E_np1 = E_hist[:, :-1, :], E_hist[:, 1:, :]

    rho_t = (rho_np1 - rho_n) / dt_out
    m_t = (m_np1 - m_n) / dt_out
    E_t = (E_np1 - E_n) / dt_out

    v_n = m_n / np.maximum(rho_n, cfg.rho_floor)
    p_n = np.maximum((cfg.gamma - 1.0) * (E_n - 0.5 * rho_n * v_n * v_n), cfg.p_floor)

    sigma_n = mu_eff * ddx_periodic(v_n, dx)

    RHS_rho = -ddx_periodic(m_n, dx)
    RHS_m = -ddx_periodic(m_n * v_n + p_n, dx) + ddx_periodic(sigma_n, dx)
    RHS_E = -ddx_periodic((E_n + p_n) * v_n - v_n * sigma_n, dx)

    res = np.stack([rho_t - RHS_rho, m_t - RHS_m, E_t - RHS_E], axis=2)  # [B,T,3,N]
    rhs = np.stack([RHS_rho, RHS_m, RHS_E], axis=2)
    rel_resid = rel_residual_rmse_like(res, rhs)

    return {
        "x": x, "t": t,
        "velocity": v_hist, "density": rho_hist, "pressure": p_hist,
        "relative_residual": float(rel_resid),
    }

# ----------------------------
# (5) 2D Darcy flow (Dirichlet)
# ----------------------------
@dataclass(frozen=True)
class Darcy2DConfig:
    x0: float = 0.0
    x1: float = 1.0
    cg_maxiter: int = 2000
    cg_tol: float = 1e-8

def apply_darcy_A(u: np.ndarray, a: np.ndarray, dx: float) -> np.ndarray:
    N = u.shape[0]
    uu = u.copy()
    uu[0, :] = 0.0; uu[-1, :] = 0.0; uu[:, 0] = 0.0; uu[:, -1] = 0.0

    axp = 0.5 * (a[1:, :] + a[:-1, :])    # (N-1,N)
    ayp = 0.5 * (a[:, 1:] + a[:, :-1])    # (N,N-1)

    Fx = axp * (uu[1:, :] - uu[:-1, :]) / dx
    Fy = ayp * (uu[:, 1:] - uu[:, :-1]) / dx

    div = np.zeros((N, N), dtype=float)
    div[1:-1, :] += (Fx[1:, :] - Fx[:-1, :]) / dx
    div[:, 1:-1] += (Fy[:, 1:] - Fy[:, :-1]) / dx

    Au = -div
    Au[0, :] = uu[0, :]; Au[-1, :] = uu[-1, :]
    Au[:, 0] = uu[:, 0]; Au[:, -1] = uu[:, -1]
    return Au

def cg_solve_darcy(u0: np.ndarray, a: np.ndarray, f: np.ndarray, dx: float, cfg: Darcy2DConfig) -> Tuple[np.ndarray, int, float]:
    N = a.shape[0]
    u = u0.copy()
    u[0, :] = 0.0; u[-1, :] = 0.0; u[:, 0] = 0.0; u[:, -1] = 0.0

    def A(v): return apply_darcy_A(v, a, dx)

    r = f - A(u)
    r[0, :] = 0.0; r[-1, :] = 0.0; r[:, 0] = 0.0; r[:, -1] = 0.0
    p = r.copy()
    rs_old = float(np.sum(r * r))
    if rs_old == 0.0:
        return u, 0, 0.0

    for it in range(cfg.cg_maxiter):
        Ap = A(p)
        denom = float(np.sum(p * Ap))
        if abs(denom) < 1e-30:
            break
        alpha = rs_old / denom
        u = u + alpha * p
        u[0, :] = 0.0; u[-1, :] = 0.0; u[:, 0] = 0.0; u[:, -1] = 0.0

        r = r - alpha * Ap
        r[0, :] = 0.0; r[-1, :] = 0.0; r[:, 0] = 0.0; r[:, -1] = 0.0
        rs_new = float(np.sum(r * r))
        if math.sqrt(rs_new) < cfg.cg_tol:
            return u, it + 1, math.sqrt(rs_new)
        p = r + (rs_new / rs_old) * p
        rs_old = rs_new

    return u, it + 1, math.sqrt(rs_old)

def solve_darcy_2d_batch(a_batch: np.ndarray, cfg: Darcy2DConfig) -> Dict[str, np.ndarray | float]:
    assert a_batch.ndim == 3
    B, N, _ = a_batch.shape
    dx = (cfg.x1 - cfg.x0) / (N - 1)

    f = np.ones((N, N), dtype=float)
    f[0, :] = 0.0; f[-1, :] = 0.0; f[:, 0] = 0.0; f[:, -1] = 0.0

    u_batch = np.zeros((B, N, N), dtype=float)
    iters = []

    for b in range(B):
        u0 = np.zeros((N, N), dtype=float)
        u, it, _ = cg_solve_darcy(u0, a_batch[b].astype(float), f, dx, cfg)
        u_batch[b] = u
        iters.append(it)

    # RMSE-like relative residual: RMS(Au - f) / RMS(f)
    Au = np.stack([apply_darcy_A(u_batch[b], a_batch[b], dx) for b in range(B)], axis=0)
    res = Au - f[None, :, :]
    rel_resid = rel_residual_rmse_like(res, f[None, :, :])

    return {"u": u_batch, "relative_residual": float(rel_resid), "cg_iters_mean": float(np.mean(iters))}

# ----------------------------
# Demo
# ----------------------------
def _demo():
    np.random.seed(0)
    batch = 4

    # Advection
    N = 256
    x = np.linspace(0.0, 1.0, N, endpoint=False)
    u0_adv = np.stack([np.sin(2*np.pi*x) + 0.25*np.cos(6*np.pi*x + 0.3*b) for b in range(batch)], axis=0)
    out_adv = solve_advection_1d_batch(u0_adv, T=200, cfg=Advection1DConfig(beta=0.1, t_end=2.0))
    print("[Advection] u:", out_adv["u"].shape, "RMSE(exact):", out_adv["rmse_exact"], "RelRes(RMS-like):", out_adv["relative_residual"])

    # Burgers
    u0_b = np.stack([0.5 + 0.5*np.sin(2*np.pi*x + 0.2*b) for b in range(batch)], axis=0)
    out_b = solve_burgers_1d_batch(u0_b, T=200, cfg=Burgers1DConfig(nu=0.01, t_end=1.0))
    print("[Burgers] u:", out_b["u"].shape, "RelRes(RMS-like):", out_b["relative_residual"])

    # DiffReact
    u0_dr = np.clip(np.stack([0.2 + 0.1*np.sin(2*np.pi*x + 0.1*b) for b in range(batch)], axis=0), 0.0, 1.0)
    out_dr = solve_diffreact_1d_batch(u0_dr, T=200, cfg=DiffReact1DConfig(nu=0.5, rho=1.0, t_end=1.0))
    print("[DiffReact] u:", out_dr["u"].shape, "RelRes(RMS-like):", out_dr["relative_residual"])

    # CNS
    xx = np.linspace(-1.0, 1.0, N, endpoint=False)
    rho0 = np.stack([1.0 + 0.1*np.cos(2*np.pi*(xx + 0.1*b)) for b in range(batch)], axis=0)
    v0   = np.stack([0.1*np.sin(2*np.pi*(xx + 0.05*b)) for b in range(batch)], axis=0)
    p0   = np.stack([1.0 + 0.05*np.sin(2*np.pi*(xx + 0.07*b)) for b in range(batch)], axis=0)
    out_cns = solve_cns_1d_batch(rho0, v0, p0, T=200, cfg=CNS1DConfig(t_end=1.0, eta=0.1, zeta=0.1))
    print("[CNS] v/rho/p:", out_cns["velocity"].shape, out_cns["density"].shape, out_cns["pressure"].shape,
          "RelRes(RMS-like):", out_cns["relative_residual"])

    # Darcy
    N2 = 64
    a_batch = 0.5 + np.random.rand(batch, N2, N2)
    out_d = solve_darcy_2d_batch(a_batch, cfg=Darcy2DConfig(cg_tol=1e-8, cg_maxiter=2000))
    print("[Darcy] u:", out_d["u"].shape, "RelRes(RMS-like):", out_d["relative_residual"], "CG iters mean:", out_d["cg_iters_mean"])

if __name__ == "__main__":
    _demo()
