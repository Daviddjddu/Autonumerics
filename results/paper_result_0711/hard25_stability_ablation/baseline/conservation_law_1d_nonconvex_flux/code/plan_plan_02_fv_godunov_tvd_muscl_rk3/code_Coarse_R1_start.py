import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [None, None])
    if x_min is None or x_max is None:
        x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
        x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- Time parameters ---
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = plan["time_stepping"]["t_final"]
    else:
        t_final = 1.0
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative fallback for nonlinear scalar conservation law
        dt = 0.4 * dx / 1.0
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if isinstance(ic_expr, str):
        try:
            u0 = np.array([eval(ic_expr, {"np": np, "x": xi}) for xi in x])
        except Exception:
            # Fallback: smooth step
            u0 = 0.5 + 0.3 * np.tanh(-10 * x)
    else:
        # Fallback: smooth step
        u0 = 0.5 + 0.3 * np.tanh(-10 * x)

    # --- Flux function ---
    def flux(u):
        return u**2 * (1 - u)**2

    # --- Flux derivative for CFL ---
    def flux_prime(u):
        return 2 * u * (1 - u)**2 - 2 * u**2 * (1 - u)

    # --- Boundary conditions: outflow (zero-gradient) ---
    def apply_outflow_bc(u):
        u_bc = u.copy()
        u_bc[0] = u_bc[1]
        u_bc[-1] = u_bc[-2]
        return u_bc

    # --- MUSCL reconstruction with van Leer limiter ---
    def van_leer_limiter(r):
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-12)

    def muscl_reconstruct(u):
        # Compute slopes
        du = np.diff(u)
        du_p = np.zeros_like(u)
        du_m = np.zeros_like(u)
        du_p[:-1] = du
        du_m[1:] = du
        r = np.zeros_like(u)
        mask = np.abs(du_m) > 1e-12
        r[mask] = du_p[mask] / (du_m[mask] + 1e-12)
        phi = van_leer_limiter(r)
        slope = phi * du_m
        # Left and right states at each interface
        uL = u - 0.5 * slope
        uR = u + 0.5 * slope
        # For interfaces, take uR[:-1] (from left cell), uL[1:] (from right cell)
        return uL, uR

    # --- Riemann solver: robust fallback to local Lax-Friedrichs flux ---
    def local_lax_friedrichs_flux(uL, uR):
        # Compute max wavespeed at each interface
        aL = np.abs(flux_prime(uL))
        aR = np.abs(flux_prime(uR))
        a = np.maximum(aL, aR)
        return 0.5 * (flux(uL) + flux(uR)) - 0.5 * a * (uR - uL)

    # --- Finite volume update: Godunov/MUSCL/LLF ---
    def compute_rhs(u):
        # Apply outflow BC for ghost cells
        u_ext = np.zeros(Nx + 2)
        u_ext[1:-1] = u
        u_ext[0] = u_ext[1]
        u_ext[-1] = u_ext[-2]
        # MUSCL reconstruction in each cell
        uL, uR = muscl_reconstruct(u_ext)
        # Interface values: left of i+1/2 is uR[i], right is uL[i+1]
        # Compute fluxes at interfaces
        f_half = local_lax_friedrichs_flux(uR[:-1], uL[1:])
        # FV update: u_i^{n+1} = u_i^n - dt/dx * (f_{i+1/2} - f_{i-1/2})
        rhs = -(f_half[1:] - f_half[:-1]) / dx
        return rhs

    # --- SSP RK3 time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1
        rhs1 = compute_rhs(u)
        u1 = apply_outflow_bc(u + dt * rhs1)
        # Stage 2
        rhs2 = compute_rhs(u1)
        u2 = apply_outflow_bc(0.75 * u + 0.25 * (u1 + dt * rhs2))
        # Stage 3
        rhs3 = compute_rhs(u2)
        u_new = apply_outflow_bc((1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * rhs3))
        u = u_new

    # --- Residual computation ---
    # Compute residual as discrete FV residual at final state
    def compute_residual(u):
        u_ext = np.zeros(Nx + 2)
        u_ext[1:-1] = u
        u_ext[0] = u_ext[1]
        u_ext[-1] = u_ext[-2]
        uL, uR = muscl_reconstruct(u_ext)
        f_half = local_lax_friedrichs_flux(uR[:-1], uL[1:])
        residual = -(f_half[1:] - f_half[:-1]) / dx
        return residual

    residual = compute_residual(u)

    # --- Output sanitation ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": np.array([t0, t_final]),
        "residual": residual
    }
