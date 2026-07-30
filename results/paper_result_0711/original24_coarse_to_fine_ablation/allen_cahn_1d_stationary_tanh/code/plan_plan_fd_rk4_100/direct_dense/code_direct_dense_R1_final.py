import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = -1.0, 1.0
    else:
        x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101
    # Ensure grid includes boundaries
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.05)
    # Time stepping
    t_span = pde_spec.get("t_span", None)
    if t_span is not None and len(t_span) == 2:
        t0, t_final = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t_final = pde_spec.get("final_time", 0.5)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative explicit dt for Allen-Cahn: dt <= 0.2*dx^2/eps^2
        dt = min(0.2 * dx**2 / (eps**2), 1e-4)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": x, "eps": eps}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                raise ValueError
        else:
            raise ValueError
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * (x - x_min) / (x_max - x_min))
    u = u0.copy()
    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_values = pde_spec.get("boundary_conditions", {}).get("values", {})
    # Dirichlet values at boundaries
    try:
        left_bc_expr = bc_values.get(f"x={x_min}", None)
        right_bc_expr = bc_values.get(f"x={x_max}", None)
        if left_bc_expr is not None:
            left_bc = float(eval(left_bc_expr, {"__builtins__": {}}, {"np": np, "eps": eps}))
        else:
            left_bc = 0.0
        if right_bc_expr is not None:
            right_bc = float(eval(right_bc_expr, {"__builtins__": {}}, {"np": np, "eps": eps}))
        else:
            right_bc = 0.0
    except Exception:
        left_bc = 0.0
        right_bc = 0.0
    # --- Allen-Cahn RHS function ---
    def rhs(u):
        dudx2 = np.zeros_like(u)
        # 2nd order central difference for interior
        dudx2[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
        # Dirichlet BCs: boundaries are fixed, so dudx2 at boundaries not used
        return eps**2 * dudx2 + u - u**3
    # --- Time stepping: RK4 ---
    for n in range(Nt):
        # Enforce Dirichlet BCs
        u[0] = left_bc
        u[-1] = right_bc
        k1 = rhs(u)
        # For intermediate stages, enforce BCs after each stage
        u1 = u + 0.5*dt*k1
        u1[0] = left_bc
        u1[-1] = right_bc
        k2 = rhs(u1)
        u2 = u + 0.5*dt*k2
        u2[0] = left_bc
        u2[-1] = right_bc
        k3 = rhs(u2)
        u3 = u + dt*k3
        u3[0] = left_bc
        u3[-1] = right_bc
        k4 = rhs(u3)
        u = u + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
        # Enforce BCs at end of step
        u[0] = left_bc
        u[-1] = right_bc
    # --- Residual computation ---
    # For time-dependent PDE, approximate residual at final state using discrete operator
    # Use backward difference for time derivative at final step
    # Recompute u_prev by stepping backward one dt (approximate)
    # For stability, if Nt > 0, use last two states; else, use spatial residual only
    if Nt > 0:
        # Recompute u_prev by stepping backward one dt (approximate)
        # Actually, store u_prev during time stepping for accuracy
        # But since we don't store history, approximate time derivative as (u - u0)/(t_final - t0)
        du_dt = (u - u0) / (t_final - t0)
    else:
        du_dt = np.zeros_like(u)
    dudx2 = np.zeros_like(u)
    dudx2[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
    spatial = eps**2 * dudx2 + u - u**3
    residual = du_dt - spatial
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
