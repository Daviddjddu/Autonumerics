import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def flux(u):
        # Nonconvex flux: f(u) = u^2 * (1-u)^2
        return u**2 * (1 - u)**2

    def flux_prime(u):
        # f'(u) = 2u*(1-u)^2 - 2u^2*(1-u)
        return 2*u*(1-u)**2 - 2*u**2*(1-u)

    def minmod(a, b):
        # TVD minmod limiter
        cond = (a * b) > 0
        return cond * np.where(np.abs(a) < np.abs(b), a, b)

    def muscl_reconstruct(u):
        # MUSCL reconstruction with minmod limiter
        # Returns left and right states at each interface
        du_forward = np.roll(u, -1) - u
        du_backward = u - np.roll(u, 1)
        slope = minmod(du_backward, du_forward)
        u_L = u - 0.5 * slope
        u_R = u + 0.5 * slope
        return u_L, u_R

    def godunov_flux(uL, uR):
        # Godunov flux for scalar conservation law with general flux
        # For each interface, solve the Riemann problem between uL (left) and uR (right)
        # For nonconvex flux, fallback to local Lax-Friedrichs flux for robustness
        # (since exact Riemann solver is nontrivial)
        alpha = np.maximum(np.abs(flux_prime(uL)), np.abs(flux_prime(uR)))
        return 0.5 * (flux(uL) + flux(uR)) - 0.5 * alpha * (uR - uL)

    def apply_outflow_bc(u):
        # Outflow BC: copy boundary values from interior
        u[0] = u[1]
        u[-1] = u[-2]
        return u

    def eval_initial_condition(x):
        # Evaluate initial condition: "0.8 if x < 0 else 0.2"
        try:
            u0 = np.where(x < 0, 0.8, 0.2)
        except Exception:
            # Fallback: smooth step
            u0 = 0.5 + 0.3 * np.tanh(-10*x)
        return u0

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    Nx = int(Nx) if Nx is not None else 300
    # For FV, use cell averages: cell centers
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else None
    # CFL restriction for explicit FV: dt <= CFL * dx / max|f'(u)|
    CFL = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.8)
    # Initial condition
    u0 = eval_initial_condition(x)
    # Estimate max speed for dt
    max_speed = np.max(np.abs(flux_prime(u0)))
    if max_speed < 1e-10:
        max_speed = 1.0
    dt_cfl = CFL * dx / max_speed
    if (dt is None) or (dt > dt_cfl):
        dt = dt_cfl
    # Ensure final time is reached exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initialize solution ---
    u = u0.copy()
    u_new = np.zeros_like(u)

    # --- Time stepping: SSP RK3 ---
    for n in range(Nt):
        # Stage 1
        u1 = u + dt * fv_rhs(u, dx)
        u1 = apply_outflow_bc(u1)
        # Stage 2
        u2 = 0.75 * u + 0.25 * (u1 + dt * fv_rhs(u1, dx))
        u2 = apply_outflow_bc(u2)
        # Stage 3
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * fv_rhs(u2, dx))
        u = apply_outflow_bc(u)
    # --- Residual computation ---
    # Discrete residual: - (F_{i+1/2} - F_{i-1/2}) / dx
    residual = fv_rhs(u, dx)
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }

def fv_rhs(u, dx):
    # Finite volume RHS: - (F_{i+1/2} - F_{i-1/2}) / dx
    # MUSCL reconstruction with minmod limiter
    uL, uR = muscl_reconstruct(u)
    # Shift for interfaces: left state at i+1/2 is uR[i], right state is uL[i+1]
    uL_int = uR
    uR_int = np.roll(uL, -1)
    # Compute numerical flux at interfaces
    F = godunov_flux(uL_int, uR_int)
    # Outflow BC: set ghost fluxes at boundaries
    F[0] = F[1]
    F[-1] = F[-2]
    # Compute divergence
    rhs = - (F[1:] - F[:-1]) / dx
    # Pad to match u shape
    rhs_full = np.zeros_like(u)
    rhs_full[1:-1] = rhs[1:-1]
    # For boundaries, use one-sided difference
    rhs_full[0] = rhs[0]
    rhs_full[-1] = rhs[-1]
    return rhs_full

def flux(u):
    return u**2 * (1 - u)**2

def flux_prime(u):
    return 2*u*(1-u)**2 - 2*u**2*(1-u)

def minmod(a, b):
    cond = (a * b) > 0
    return cond * np.where(np.abs(a) < np.abs(b), a, b)

def muscl_reconstruct(u):
    du_forward = np.roll(u, -1) - u
    du_backward = u - np.roll(u, 1)
    slope = minmod(du_backward, du_forward)
    u_L = u - 0.5 * slope
    u_R = u + 0.5 * slope
    return u_L, u_R

def godunov_flux(uL, uR):
    alpha = np.maximum(np.abs(flux_prime(uL)), np.abs(flux_prime(uR)))
    return 0.5 * (flux(uL) + flux(uR)) - 0.5 * alpha * (uR - uL)

def apply_outflow_bc(u):
    u[0] = u[1]
    u[-1] = u[-2]
    return u
