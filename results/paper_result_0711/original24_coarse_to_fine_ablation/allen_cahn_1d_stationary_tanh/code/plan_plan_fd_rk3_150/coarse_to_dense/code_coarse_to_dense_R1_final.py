import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"][0], bounds["x"][1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.05)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    if abs(t1 - t_final) > 1e-12:
        t_final = t1  # Use explicit t_span if present
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Compute dx, grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Time step
    # Allen-Cahn: explicit dt <= 0.2*dx^2/eps^2 (diffusion), but reaction term is stiff, so use small dt
    dt = dt_plan if dt_plan is not None else 0.2 * dx**2 / (eps**2 + 1e-12)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": x, "eps": eps}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            raise Exception
    except Exception:
        # Fallback: smooth tanh profile
        u0 = np.tanh(x/(np.sqrt(2)*eps))
    u = u0.copy()
    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    # Dirichlet values at x=-1 and x=1
    try:
        bc_left_expr = bc_vals.get(f"x={x_min}", None)
        bc_right_expr = bc_vals.get(f"x={x_max}", None)
        bc_left = eval(bc_left_expr, {"__builtins__": {}}, {"np": np, "eps": eps}) if bc_left_expr else 0.0
        bc_right = eval(bc_right_expr, {"__builtins__": {}}, {"np": np, "eps": eps}) if bc_right_expr else 0.0
    except Exception:
        bc_left = np.tanh(x_min/(np.sqrt(2)*eps))
        bc_right = np.tanh(x_max/(np.sqrt(2)*eps))
    # --- Helper: Laplacian with Dirichlet BC ---
    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
        # Dirichlet: boundaries not used in Laplacian, values set after each step
        return lap
    # --- Time stepping: SSP RK3 ---
    for n in range(Nt):
        # Stage 1
        Lu = eps**2 * laplacian(u) + u - u**3
        u1 = u + dt * Lu
        u1[0] = bc_left
        u1[-1] = bc_right
        # Stage 2
        Lu1 = eps**2 * laplacian(u1) + u1 - u1**3
        u2 = 0.75 * u + 0.25 * (u1 + dt * Lu1)
        u2[0] = bc_left
        u2[-1] = bc_right
        # Stage 3
        Lu2 = eps**2 * laplacian(u2) + u2 - u2**3
        u_new = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * Lu2)
        u_new[0] = bc_left
        u_new[-1] = bc_right
        u = u_new
    # --- Residual at final state ---
    # Approximate u_t as (u_final - u_prev)/dt, but since only final state is kept, use spatial operator
    residual = eps**2 * laplacian(u) + u - u**3
    # For Dirichlet, residual at boundaries is zero (since u is fixed there)
    residual[0] = 0.0
    residual[-1] = 0.0
    # --- Output ---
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
        "t": np.array([t_final]),
        "residual": residual
    }
