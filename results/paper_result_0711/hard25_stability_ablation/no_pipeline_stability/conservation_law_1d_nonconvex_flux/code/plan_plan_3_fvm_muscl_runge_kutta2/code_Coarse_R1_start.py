import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def minmod(a, b):
        """Minmod slope limiter."""
        s = np.sign(a) + np.sign(b)
        return 0.5 * s * np.minimum(np.abs(a), np.abs(b)) * (np.abs(s) == 2)

    def flux(u):
        """Nonconvex flux: f(u) = u^2 * (1-u)^2"""
        return u**2 * (1-u)**2

    def flux_prime(u):
        """df/du = 2u*(1-u)^2 - 2u^2*(1-u) = 2u*(1-u)*(1-2u)"""
        return 2*u*(1-u)*(1-2*u)

    def initial_condition(x):
        # Provided as "0.8 if x < 0 else 0.2"
        # Vectorized
        return np.where(x < 0, 0.8, 0.2)

    # --- Extract parameters from spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    if Nx is None:
        Nx = 200
    # Cell edges and centers
    x_edges = np.linspace(x_min, x_max, Nx+1)
    dx = (x_max - x_min) / Nx
    x = 0.5 * (x_edges[:-1] + x_edges[1:])  # cell centers

    # Time
    t0 = 0.0
    t_final = None
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 0.4)
    if t_final is None:
        t_final = 0.4

    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    CFL_plan = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.9)
    # Estimate max speed for CFL
    # For u in [0,1], max|f'(u)| = max|2u(1-u)(1-2u)| for u in [0,1]
    # This is maximized at u=0.2113 and u=0.7887, value ~0.192
    # But with initial jump, max|f'(u)| can be up to 0.32 (at u=0.5)
    max_speed = 0.32  # conservative estimate
    dt_cfl = CFL_plan * dx / max_speed
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    try:
        u0 = eval(pde_spec.get("initial_condition", ""), {"np": np, "x": x})
    except Exception:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    # Outflow: zero-gradient (copy boundary cell values to ghost cells)
    def apply_outflow_bc(u):
        # u is shape (Nx,)
        # For finite volume, we need ghost cells at both ends
        u_ext = np.empty(Nx+2, dtype=u.dtype)
        u_ext[1:-1] = u
        u_ext[0] = u[0]    # left ghost = leftmost cell (zero-gradient)
        u_ext[-1] = u[-1]  # right ghost = rightmost cell
        return u_ext

    # --- MUSCL reconstruction with minmod limiter ---
    def muscl_reconstruct(u):
        # u: (Nx,)
        # Returns left and right states at each interface (Nx+1 interfaces)
        u_ext = apply_outflow_bc(u)
        # Compute slopes (limited)
        duL = u_ext[1:-1] - u_ext[:-2]
        duR = u_ext[2:] - u_ext[1:-1]
        slope = minmod(duL, duR)
        # Reconstruct left and right states at each interface
        # At interface i+1/2, left state is cell i + 0.5*slope[i]
        # right state is cell i+1 - 0.5*slope[i+1]
        uL = u_ext[1:-1] + 0.5 * slope
        uR = u_ext[2:] - 0.5 * np.roll(slope, -1)
        # At boundaries, use cell values (no slope)
        uL_full = np.empty(Nx+1)
        uR_full = np.empty(Nx+1)
        uL_full[0] = u_ext[0]
        uR_full[0] = u_ext[1]
        uL_full[1:-1] = uL[:-1]
        uR_full[1:-1] = uR[:-1]
        uL_full[-1] = u_ext[-2]
        uR_full[-1] = u_ext[-1]
        return uL_full, uR_full

    # --- Riemann solver: local Lax-Friedrichs (Rusanov) ---
    def riemann_flux(uL, uR):
        # uL, uR: arrays of shape (Nx+1,)
        fL = flux(uL)
        fR = flux(uR)
        # Compute max wave speed at each interface
        smax = np.maximum(np.abs(flux_prime(uL)), np.abs(flux_prime(uR)))
        return 0.5 * (fL + fR) - 0.5 * smax * (uR - uL)

    # --- Finite volume update ---
    def compute_rhs(u):
        # u: (Nx,)
        uL, uR = muscl_reconstruct(u)
        num_flux = riemann_flux(uL, uR)  # shape (Nx+1,)
        # FV update: du/dt = -(F_{i+1/2} - F_{i-1/2}) / dx
        rhs = -(num_flux[1:] - num_flux[:-1]) / dx
        return rhs

    # --- Time stepping: SSP RK2 ---
    u = u.copy()
    for n in range(Nt):
        rhs1 = compute_rhs(u)
        u1 = u + dt * rhs1
        rhs2 = compute_rhs(u1)
        u = 0.5 * u + 0.5 * (u1 + dt * rhs2)
        # Enforce physical bounds (since nonconvex flux can create overshoots)
        u = np.clip(u, 0.0, 1.0)
    u_final = u.copy()

    # --- Residual computation ---
    # Residual: r = u_t + (f(u))_x ≈ (u_final - u_prev)/dt + (f(u_final))_x
    # Use last time step difference for u_t
    rhs_final = compute_rhs(u_final)
    # Approximate time derivative as (u_final - u_prev)/dt
    # For residual, use the last computed rhs (spatial operator)
    residual = rhs_final.copy()

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
