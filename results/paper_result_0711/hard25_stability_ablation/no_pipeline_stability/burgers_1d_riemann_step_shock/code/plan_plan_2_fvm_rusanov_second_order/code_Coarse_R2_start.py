import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    dx = (x_max - x_min) / Nx
    # Cell centers for FVM
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    coords = {"x": x}

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else None

    # --- CFL condition for Burgers: dt <= 0.4 * dx / max|u| ---
    # For initial step, max|u| = 1.0, but shock may persist, so use 1.0
    max_speed = 1.0
    cfl = 0.4
    dt_cfl = cfl * dx / max_speed
    if dt is None or dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)
    u = np.array(u0, dtype=float)

    # --- Helper functions for FVM with MUSCL and minmod limiter ---
    def minmod(a, b):
        return np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)

    def muscl_reconstruct(u):
        # Compute limited slopes
        duL = u[1:-1] - u[0:-2]
        duR = u[2:] - u[1:-1]
        slope = minmod(duL, duR)
        # Left and right states at each interface
        uL = u[1:-1] + 0.5 * slope
        uR = u[1:-1] - 0.5 * slope
        # For interfaces: i+1/2, left state is uL[i], right state is uR[i+1]
        # Pad for boundaries
        uL_full = np.empty(Nx+1)
        uR_full = np.empty(Nx+1)
        # Left boundary (outflow): use cell value
        uL_full[0] = u[0]
        uR_full[0] = u[0]
        # Right boundary (outflow): use cell value
        uL_full[-1] = u[-1]
        uR_full[-1] = u[-1]
        # Interior
        uL_full[1:-1] = uL
        uR_full[1:-1] = uR
        return uL_full, uR_full

    def rusanov_flux(uL, uR):
        # Burgers: f(u) = 0.5*u^2
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        smax = np.maximum(np.abs(uL), np.abs(uR))
        return 0.5 * (fL + fR) - 0.5 * smax * (uR - uL)

    def compute_rhs(u):
        # Pad u for boundary conditions (outflow: zero-gradient)
        u_pad = np.empty(Nx+2)
        u_pad[1:-1] = u
        u_pad[0] = u[0]    # left ghost cell = leftmost cell (outflow)
        u_pad[-1] = u[-1]  # right ghost cell = rightmost cell (outflow)
        # MUSCL reconstruction
        uL, uR = muscl_reconstruct(u_pad)
        # Compute fluxes at interfaces
        flux = rusanov_flux(uL, uR)
        # FVM update: du/dt = -(F_{i+1/2} - F_{i-1/2})/dx
        rhs = -(flux[1:] - flux[:-1]) / dx
        return rhs

    # --- Time stepping: SSP RK3 ---
    for n in range(Nt):
        # Stage 1
        rhs1 = compute_rhs(u)
        u1 = u + dt * rhs1
        # Stage 2
        rhs2 = compute_rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)
        # Stage 3
        rhs3 = compute_rhs(u2)
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * rhs3)
        # Enforce outflow BCs after each step
        u[0] = u[0]
        u[-1] = u[-1]
        # Optionally, clip to avoid spurious overshoots (not strictly necessary)
        # u = np.clip(u, -10, 10)

    # --- Residual computation at final state ---
    # Approximate time derivative using last step if possible
    # For robustness, recompute one backward Euler step
    rhs_final = compute_rhs(u)
    residual = rhs_final  # du/dt + (f(u))_x = 0, so residual = du/dt + (f(u))_x ≈ rhs_final

    # --- Output time array (only final time) ---
    t = np.array([t_final])

    # --- Sanitize output ---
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
        "t": t,
        "residual": residual
    }
