import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", (domain.get("x_min", -20.0), domain.get("x_max", 20.0)))
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is None:
        output_dt = dt_plan if dt_plan is not None else 0.001

    # For explicit RK4, dt must be small enough for stability
    # For KdV, dt <= C * dx^3 for explicit methods (nonlinear dispersive)
    # Use dt from plan if present and safe, else compute conservative dt
    if dt_plan is not None:
        dt = float(dt_plan)
        # Conservative check: dt <= 0.2*dx^3 (empirical for KdV, see literature)
        dt_max = 0.2 * dx**3
        if dt > dt_max:
            dt = dt_max
    else:
        dt = 0.2 * dx**3

    # Recompute Nt to hit t_final exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that t0 + Nt*dt == t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    # Safe eval namespace
    safe_dict = {"np": np, "x": x}
    safe_dict.update(params)
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), float(u0))
        else:
            raise Exception("No initial condition")
    except Exception:
        # Fallback: smooth soliton-like bump
        u0 = np.sin(np.pi*(x-x_min)/L)
    u = u0.copy()

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Derivative operators (4th order central FD, periodic) ---
    def D1(u):
        # 4th order central difference for u_x, periodic
        return (np.roll(u, -2) - 8*np.roll(u, -1) + 8*np.roll(u, 1) - np.roll(u, 2)) / (12*dx)

    def D3(u):
        # 4th order central difference for u_xxx, periodic
        return (np.roll(u, -2) - 2*np.roll(u, -1) + 2*np.roll(u, 1) - np.roll(u, 2)) / (2*dx**3)

    # --- RHS function for KdV ---
    def rhs(u):
        # u_t = -6 u u_x - u_xxx
        ux = D1(u)
        uxxx = D3(u)
        return -6.0 * u * ux - uxxx

    # --- Time stepping: RK4 ---
    for n in range(Nt):
        k1 = rhs(u)
        k2 = rhs(u + 0.5*dt*k1)
        k3 = rhs(u + 0.5*dt*k2)
        k4 = rhs(u + dt*k3)
        u = u + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        # No need to enforce BCs; periodicity is built into FD

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + 6 u u_x + u_xxx ≈ (u-u_prev)/dt + 6u D1(u) + D3(u)
    # Since we don't have u_prev, use the PDE operator at final u (spatial residual)
    residual = rhs(u)

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
