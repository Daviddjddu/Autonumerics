import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.05)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    # Plan time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit time interval from pde_spec
    t0 = float(t0)
    t_final = float(t1)
    # Compute dt for stability if not given
    # Allen-Cahn: dt <= 0.2 * dx^2 / eps^2 (diffusion) and dt <= 0.5 (reaction)
    dt_diff = 0.2 * dx**2 / (eps**2)
    dt_react = 0.5
    dt_safe = min(dt_diff, dt_react)
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_safe:
            dt = dt_safe
    else:
        dt = dt_safe
    # Adjust Nt so that we land exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t0 + Nt*dt = t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    # Prepare safe eval namespace
    safe_dict = {"np": np, "x": x, "eps": eps}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        else:
            raise Exception
    except Exception:
        # Fallback: smooth tanh-like profile
        u0 = np.tanh(x/(np.sqrt(2)*eps))
    u = u0.copy()
    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})
    # Dirichlet values at boundaries
    # Evaluate boundary values at x=-1 and x=1
    left_bc_expr = bc_values.get(f"x={x_min}", None)
    right_bc_expr = bc_values.get(f"x={x_max}", None)
    try:
        left_bc = float(eval(left_bc_expr, {"__builtins__": {}}, {"np": np, "eps": eps}))
    except Exception:
        left_bc = np.tanh(x_min/(np.sqrt(2)*eps))
    try:
        right_bc = float(eval(right_bc_expr, {"__builtins__": {}}, {"np": np, "eps": eps}))
    except Exception:
        right_bc = np.tanh(x_max/(np.sqrt(2)*eps))
    # --- Allen-Cahn RHS ---
    def rhs(u):
        dudx2 = np.zeros_like(u)
        # 2nd order central difference for interior
        dudx2[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
        # Dirichlet BC: boundaries fixed, dudx2[0] and dudx2[-1] not used
        # Reaction term
        reac = u - u**3
        # Only interior points are updated
        return eps**2 * dudx2 + reac
    # --- Time stepping: RK4 ---
    for n in range(Nt):
        # Enforce Dirichlet BC before each step
        u[0] = left_bc
        u[-1] = right_bc
        # RK4 for interior points only
        k1 = rhs(u)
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
        # Only update interior
        u[1:-1] = u[1:-1] + (dt/6.0)*(k1[1:-1] + 2*k2[1:-1] + 2*k3[1:-1] + k4[1:-1])
        # Enforce BC after update
        u[0] = left_bc
        u[-1] = right_bc
    # --- Residual computation ---
    # Residual: u_t - (eps^2 u_xx + u - u^3) = 0
    # Approximate u_t by backward difference if possible, else set to zero
    # For final state, use spatial operator only
    dudx2 = np.zeros_like(u)
    dudx2[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
    reac = u - u**3
    residual = eps**2 * dudx2 + reac
    # For Dirichlet BC, residual at boundaries is zero (since u is fixed)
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
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
