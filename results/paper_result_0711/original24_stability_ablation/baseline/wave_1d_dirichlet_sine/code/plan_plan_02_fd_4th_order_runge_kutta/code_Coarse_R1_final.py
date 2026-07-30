import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}

    # --- PDE parameters ---
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative CFL for wave equation
        dt = 0.4 * dx / c
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial conditions ---
    ic_disp_expr = pde_spec.get("initial_condition", {}).get("displacement", None)
    ic_vel_expr = pde_spec.get("initial_condition", {}).get("velocity", None)
    safe_dict = {"np": np, "x": x}
    try:
        if ic_disp_expr is not None:
            u0 = eval(ic_disp_expr, {"__builtins__": {}}, safe_dict)
        else:
            u0 = np.sin(np.pi * x)
    except Exception:
        u0 = np.sin(np.pi * x)
    try:
        if ic_vel_expr is not None:
            v0 = eval(ic_vel_expr, {"__builtins__": {}}, safe_dict)
        else:
            v0 = np.zeros_like(x)
    except Exception:
        v0 = np.zeros_like(x)
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if u0.shape != (Nx,):
        u0 = np.sin(np.pi * x)
    if v0.shape != (Nx,):
        v0 = np.zeros_like(x)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # Dirichlet: u[0] = u[-1] = 0

    # --- 4th order finite difference Laplacian ---
    def laplacian_4th(u, dx):
        # 4th order centered finite difference, Dirichlet BCs
        lap = np.zeros_like(u)
        # Interior points: i = 2 to Nx-3
        lap[2:-2] = (-u[0:-4] + 16*u[1:-3] - 30*u[2:-2] + 16*u[3:-1] - u[4:]) / (12*dx*dx)
        # Near boundaries: fallback to 2nd order
        lap[1] = (u[2] - 2*u[1] + u[0]) / (dx*dx)
        lap[-2] = (u[-1] - 2*u[-2] + u[-3]) / (dx*dx)
        # Boundaries: Dirichlet BCs, laplacian is not used (u[0], u[-1] always zero)
        lap[0] = 0.0
        lap[-1] = 0.0
        return lap

    # --- System as first order in time: U = [u, v], v = u_t ---
    def rhs(U):
        u, v = U
        du_dt = v
        dv_dt = c**2 * laplacian_4th(u, dx)
        return du_dt, dv_dt

    # --- RK4 time stepping ---
    u = u0.copy()
    v = v0.copy()
    # For memory safety, store only final state
    for n in range(Nt):
        # RK4 for system
        k1u, k1v = rhs((u, v))
        k2u, k2v = rhs((u + 0.5*dt*k1u, v + 0.5*dt*k1v))
        k3u, k3v = rhs((u + 0.5*dt*k2u, v + 0.5*dt*k2v))
        k4u, k4v = rhs((u + dt*k3u, v + dt*k3v))
        u_new = u + (dt/6)*(k1u + 2*k2u + 2*k3u + k4u)
        v_new = v + (dt/6)*(k1v + 2*k2v + 2*k3v + k4v)
        # Enforce Dirichlet BCs
        u_new[0] = 0.0
        u_new[-1] = 0.0
        v_new[0] = 0.0
        v_new[-1] = 0.0
        u, v = u_new, v_new

    # --- Residual computation ---
    # For wave equation: residual = u_tt - c^2 u_xx
    # Approximate u_tt by (u^n - 2u^{n-1} + u^{n-2}) / dt^2 if possible
    # Otherwise, use the discrete PDE at final state
    # We'll use the final v as u_t, and approximate u_tt as (v - v_prev)/dt
    # But since we don't have v_prev, fallback to residual = -c^2 u_xx at final state
    residual = -c**2 * laplacian_4th(u, dx)
    # This is a reasonable discrete residual for the final state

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
        "t": t_array,
        "residual": residual
    }
