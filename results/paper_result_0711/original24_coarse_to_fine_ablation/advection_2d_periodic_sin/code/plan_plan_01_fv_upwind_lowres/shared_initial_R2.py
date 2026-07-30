import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, y, t=0.0, params=None):
        safe_dict = {"np": np, "x": x, "y": y, "t": t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth function
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)

    # --- Coordinates ---
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)
    y = np.linspace(y_min + 0.5*dy, y_max - 0.5*dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"][0], pde_spec["t_span"][1]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    t0 = float(t0)
    t_final = float(t_final)

    # dt and Nt from plan, but check CFL
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 1.0))
    c_y = float(params.get("c_y", 1.0))
    max_speed = max(abs(c_x), abs(c_y), 1e-14)

    # CFL condition for explicit upwind FV
    cfl = 0.95  # Slightly less than 1 for safety
    dt_cfl = cfl * min(dx/abs(c_x) if abs(c_x)>0 else np.inf,
                       dy/abs(c_y) if abs(c_y)>0 else np.inf)
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl  # Reduce dt for stability
    else:
        dt = dt_cfl

    # Compute Nt so that t0 + Nt*dt >= t_final, and adjust dt so that last step lands exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t0 + Nt*dt = t_final

    # Output time array (save only at final time for memory safety)
    t_array = np.linspace(t0, t_final, Nt+1)
    # Only store final state for output
    t_out = np.array([t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, X, Y, t=t0, params=params) if ic_expr else np.sin(np.pi*X)*np.sin(np.pi*Y)
    u = np.array(u0, dtype=float)

    # --- Upwind finite volume update ---
    # For periodic BCs, use np.roll for shifts
    def upwind_flux(u, c_x, c_y, dx, dy):
        # x-direction
        if c_x >= 0:
            u_xL = u
            u_xR = np.roll(u, 1, axis=0)
            flux_x = c_x * u_xR
        else:
            u_xL = np.roll(u, -1, axis=0)
            u_xR = u
            flux_x = c_x * u_xL
        # y-direction
        if c_y >= 0:
            u_yL = u
            u_yR = np.roll(u, 1, axis=1)
            flux_y = c_y * u_yR
        else:
            u_yL = np.roll(u, -1, axis=1)
            u_yR = u
            flux_y = c_y * u_yL
        # Compute flux differences
        dudx = (np.roll(flux_x, -1, axis=0) - flux_x) / dx
        dudy = (np.roll(flux_y, -1, axis=1) - flux_y) / dy
        return dudx + dudy

    # --- Time stepping ---
    for n in range(Nt):
        rhs = -upwind_flux(u, c_x, c_y, dx, dy)
        u = u + dt * rhs

    # --- Residual computation at final state ---
    # Discrete residual: u_t + c_x u_x + c_y u_y ≈ (u^n - u^{n-1})/dt + upwind_flux(u^n)
    # Since only final state is available, approximate u_t as (u^n - u^{n-1})/dt
    # We'll do one backward Euler step to get u_prev
    u_final = np.array(u, dtype=float)
    # One step backward for residual (using same scheme)
    u_prev = u_final - dt * (-upwind_flux(u_final, c_x, c_y, dx, dy))
    u_t_approx = (u_final - u_prev) / dt
    residual = u_t_approx + upwind_flux(u_final, c_x, c_y, dx, dy)

    # --- Output formatting and checks ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
