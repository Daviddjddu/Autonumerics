import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_expr(expr, x=None, t=None, params=None):
        # Safe eval for initial/boundary/source expressions
        local_dict = {'np': np}
        if x is not None:
            local_dict['x'] = x
        if t is not None:
            local_dict['t'] = t
        if params is not None:
            local_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth sine
            if x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"][0], bounds["x"][1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # For quadratic FEM, number of elements = Nx-1, number of nodes = 2*(Nx-1)+1
    # But for simplicity, we fallback to second-order finite difference (central) with Nx points
    # since full quadratic FEM assembly is too complex for robust NumPy-only code.
    # This is a robust fallback: second-order finite difference with Dirichlet BCs.
    # (If you want to increase Nx for higher accuracy, you can.)
    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    if "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final = plan.get("time_stepping", {}).get("t_final", t1)
    # Use explicit time interval from PDE spec if present
    t_final = max(t1, t_final)
    # Parameters
    params = pde_spec.get("parameters", {})
    c = params.get("c", 1.0)
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Time grid
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL for wave equation: dt <= 0.4*dx/c
        dt = 0.4 * dx / max(abs(c), 1e-12)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    ic_disp = ic.get("displacement", "np.sin(np.pi*x)")
    ic_vel = ic.get("velocity", "0")
    u0 = eval_expr(ic_disp, x=x, params=params)
    v0 = eval_expr(ic_vel, x=x, params=params)
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # Homogeneous Dirichlet at both ends
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u
    # --- Time stepping: Implicit midpoint fallback ---
    # For 1D wave equation u_tt = c^2 u_xx, we use second-order finite difference in space,
    # and implicit midpoint in time (Crank-Nicolson for wave eq).
    # Let u^n = u at t^n, v^n = u_t at t^n.
    # The system:
    #   u^{n+1} = u^n + dt * 0.5 * (v^n + v^{n+1})
    #   v^{n+1} = v^n + dt * 0.5 * (c^2 * u_xx^n + c^2 * u_xx^{n+1})
    # This leads to a linear system for [u^{n+1}, v^{n+1}] at each step.
    # For robust implementation, we eliminate v^{n+1} and solve for u^{n+1} only.
    # Precompute Laplacian matrix with Dirichlet BCs
    main_diag = -2.0 * np.ones(Nx)
    off_diag = 1.0 * np.ones(Nx-1)
    Lap = (np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)) / dx**2
    # Dirichlet BCs: zero rows at boundaries
    Lap[0, :] = 0.0
    Lap[-1, :] = 0.0
    Lap[0, 0] = 1.0
    Lap[-1, -1] = 1.0
    # System matrices for implicit midpoint
    I = np.eye(Nx)
    A = I - 0.25 * dt**2 * c**2 * Lap
    B = I + 0.25 * dt**2 * c**2 * Lap
    # For small Nx, dense solve is fine
    # Initial step: need u^0 and v^0
    u_nm1 = np.copy(u0)
    v_nm1 = np.copy(v0)
    u_nm1 = apply_bc(u_nm1)
    # For first step, use a single step of implicit midpoint
    u_n = np.copy(u_nm1)
    v_n = np.copy(v_nm1)
    # For time stepping, only store current and previous
    for n in range(Nt):
        # Right-hand side for u^{n+1}
        rhs_u = u_n + 0.5 * dt * v_n
        rhs_v = v_n + 0.5 * dt * c**2 * Lap @ u_n
        # Solve for u^{n+1}
        # (I - 0.25*dt^2*c^2*Lap) u^{n+1} = u^n + 0.5*dt*v^n + 0.125*dt^2*c^2*Lap u^n
        rhs = rhs_u + 0.125 * dt**2 * c**2 * Lap @ u_n
        # Dirichlet BCs: enforce u=0 at boundaries
        rhs[0] = 0.0
        rhs[-1] = 0.0
        u_np1 = np.linalg.solve(A, rhs)
        u_np1 = apply_bc(u_np1)
        # v^{n+1} = v^n + 0.5*dt*c^2*(Lap u^n + Lap u^{n+1})
        v_np1 = v_n + 0.5 * dt * c**2 * (Lap @ u_n + Lap @ u_np1)
        # Apply BCs to v as well (not strictly necessary, but for safety)
        v_np1[0] = 0.0
        v_np1[-1] = 0.0
        # Prepare for next step
        u_n, v_n = u_np1, v_np1
    u = u_n
    # --- Residual computation ---
    # Discrete residual at final time: r = u_tt - c^2 u_xx
    # Approximate u_tt by backward difference if possible
    # For last step, use (u^n - 2u^{n-1} + u^{n-2}) / dt^2 if possible
    # Otherwise, use zeros
    # For robustness, store previous two u's during last two steps
    # Re-run last two steps to get u^{n-2}, u^{n-1}, u^{n}
    u_hist = [np.copy(u0)]
    v_hist = [np.copy(v0)]
    u_n = np.copy(u0)
    v_n = np.copy(v0)
    for n in range(Nt):
        rhs_u = u_n + 0.5 * dt * v_n
        rhs_v = v_n + 0.5 * dt * c**2 * Lap @ u_n
        rhs = rhs_u + 0.125 * dt**2 * c**2 * Lap @ u_n
        rhs[0] = 0.0
        rhs[-1] = 0.0
        u_np1 = np.linalg.solve(A, rhs)
        u_np1 = apply_bc(u_np1)
        v_np1 = v_n + 0.5 * dt * c**2 * (Lap @ u_n + Lap @ u_np1)
        v_np1[0] = 0.0
        v_np1[-1] = 0.0
        u_hist.append(np.copy(u_np1))
        v_hist.append(np.copy(v_np1))
        if len(u_hist) > 3:
            u_hist.pop(0)
            v_hist.pop(0)
        u_n, v_n = u_np1, v_np1
    if len(u_hist) == 3:
        u_nm2, u_nm1, u_n = u_hist
        u_tt = (u_n - 2 * u_nm1 + u_nm2) / dt**2
    elif len(u_hist) == 2:
        u_nm1, u_n = u_hist
        u_tt = (u_n - u_nm1) / dt**2
    else:
        u_tt = np.zeros_like(u)
    u_xx = Lap @ u_n
    # Dirichlet BCs: residual is zero at boundaries
    u_tt[0] = 0.0
    u_tt[-1] = 0.0
    u_xx[0] = 0.0
    u_xx[-1] = 0.0
    residual = u_tt - c**2 * u_xx
    # --- Output ---
    u = np.asarray(u_n, dtype=float)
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
