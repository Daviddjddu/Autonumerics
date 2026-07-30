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
        # Returns left and right states at each cell (for FV interface)
        du_forward = np.roll(u, -1) - u
        du_backward = u - np.roll(u, 1)
        slope = minmod(du_backward, du_forward)
        u_L = u - 0.5 * slope
        u_R = u + 0.5 * slope
        return u_L, u_R

    def godunov_flux(uL, uR):
        # Local Lax-Friedrichs flux for robustness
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
    # Add ghost cells for boundary conditions
    u = np.zeros(Nx + 2)
    u[1:-1] = u0
    u = apply_outflow_bc(u)

    # --- Finite volume RHS ---
    def fv_rhs(u, dx):
        # u: with ghost cells, shape (Nx+2,)
        u_L, u_R = muscl_reconstruct(u)
        # At each interface i+1/2, left state is u_R[i], right state is u_L[i+1]
        uL_int = u_R[:-1]    # left of interface
        uR_int = u_L[1:]     # right of interface
        # Compute numerical flux at interfaces (Nx+1 interfaces)
        F = godunov_flux(uL_int, uR_int)
        # Outflow BC: set ghost fluxes at boundaries
        F[0] = F[1]
        F[-1] = F[-2]
        # FV update: u_i^{n+1} = u_i^n - dt/dx * (F_{i+1/2} - F_{i-1/2})
        rhs = - (F[1:] - F[:-1]) / dx  # shape (Nx,)
        return rhs

    # --- Time stepping: SSP RK3 ---
    for n in range(Nt):
        # Stage 1
        rhs1 = fv_rhs(u, dx)
        u1 = u.copy()
        u1[1:-1] += dt * rhs1
        u1 = apply_outflow_bc(u1)
        # Stage 2
        rhs2 = fv_rhs(u1, dx)
        u2 = u.copy()
        u2[1:-1] = 0.75 * u[1:-1] + 0.25 * (u1[1:-1] + dt * rhs2)
        u2 = apply_outflow_bc(u2)
        # Stage 3
        rhs3 = fv_rhs(u2, dx)
        u_new = u.copy()
        u_new[1:-1] = (1.0/3.0) * u[1:-1] + (2.0/3.0) * (u2[1:-1] + dt * rhs3)
        u = apply_outflow_bc(u_new)

    # --- Residual computation ---
    residual = np.zeros(Nx)
    rhs_final = fv_rhs(u, dx)
    residual[:] = rhs_final

    # --- Output ---
    u_out = np.asarray(u[1:-1], dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }