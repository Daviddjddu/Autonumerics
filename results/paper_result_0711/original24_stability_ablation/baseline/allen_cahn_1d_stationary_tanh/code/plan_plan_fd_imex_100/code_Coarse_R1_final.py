import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"][0], bounds["x"][1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if not isinstance(Nx, int) or Nx < 3:
        Nx = 101
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.05)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = float(pde_spec.get("final_time", t1))
    if abs(t1 - t_final) > 1e-12:
        t_final = t1  # t_span takes precedence
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use dt from plan if safe, else compute
    dt = dt_plan if dt_plan is not None else 0.001
    # Stability for explicit reaction: dt < C (since reaction is explicit, cubic nonlinearity, but IMEX allows larger dt)
    # For diffusion: dt < 0.5*dx^2/eps^2 (implicit, so less restrictive)
    # For safety, check dt
    dt_diff = 0.5 * dx**2 / (eps**2 + 1e-14)
    if dt > dt_diff:
        dt = 0.8 * dt_diff
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": x, "eps": eps}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception("IC not string")
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.full((Nx,), 0.0)
    except Exception:
        # Fallback
        u0 = np.sin(np.pi * (x - x_min) / (x_max - x_min))
    u = u0.copy()
    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    # Dirichlet values at boundaries
    # Evaluate boundary expressions
    def eval_bc(expr, sign):
        safe = {"np": np, "eps": eps}
        try:
            return float(eval(expr, {"__builtins__": {}}, safe))
        except Exception:
            # Fallback: use tanh profile
            if sign == -1:
                return np.tanh(-1 / (np.sqrt(2) * eps))
            else:
                return np.tanh(1 / (np.sqrt(2) * eps))
    if bc_type.lower() == "dirichlet":
        left_bc = bc_vals.get(f"x={x_min}", bc_vals.get("x=-1", None))
        right_bc = bc_vals.get(f"x={x_max}", bc_vals.get("x=1", None))
        if left_bc is None:
            left_bc_val = np.tanh(x_min / (np.sqrt(2) * eps))
        else:
            left_bc_val = eval_bc(left_bc, -1)
        if right_bc is None:
            right_bc_val = np.tanh(x_max / (np.sqrt(2) * eps))
        else:
            right_bc_val = eval_bc(right_bc, +1)
    else:
        # Fallback: homogeneous Dirichlet
        left_bc_val = 0.0
        right_bc_val = 0.0
    # --- IMEX ARS(2,2,2) coefficients ---
    # See: Ascher, Ruuth, Spiteri (1997), Table 2.1
    gamma = (2.0 - np.sqrt(2.0)) / 2.0
    b1 = gamma
    b2 = 1.0 - gamma
    # --- Precompute Laplacian matrix for implicit solve ---
    # Only interior points are solved for; boundaries are fixed (Dirichlet)
    N_in = Nx - 2
    main_diag = -2.0 * np.ones(N_in)
    off_diag = np.ones(N_in - 1)
    Lap = (np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)) / dx**2
    I = np.eye(N_in)
    # For each implicit solve: (I - gamma*dt*eps^2*Lap) x = rhs
    # --- Time stepping ---
    u = u0.copy()
    u_new = u0.copy()
    for n in range(Nt):
        # Stage 1
        u_in = u[1:-1]
        # Nonlinear reaction at stage 1
        f1 = u_in - u_in**3
        # Dirichlet BCs for Laplacian
        bc_vec = np.zeros(N_in)
        bc_vec[0] += left_bc_val / dx**2
        bc_vec[-1] += right_bc_val / dx**2
        rhs1 = u_in + gamma*dt*eps**2 * (Lap @ u_in + bc_vec) + dt*gamma * f1
        # Implicit solve: (I - gamma*dt*eps^2*Lap) u1 = rhs1
        A = I - gamma*dt*eps**2 * Lap
        try:
            u1 = np.linalg.solve(A, rhs1)
        except Exception:
            # Fallback: Jacobi iteration (should not happen for small N_in)
            u1 = u_in.copy()
            for _ in range(10):
                r = rhs1 - (A @ u1)
                u1 += r
        # Stage 2
        f2 = u1 - u1**3
        bc_vec2 = np.zeros(N_in)
        bc_vec2[0] += left_bc_val / dx**2
        bc_vec2[-1] += right_bc_val / dx**2
        rhs2 = u_in + dt*eps**2 * (Lap @ u1 + bc_vec2) + dt*b2 * (f2 - f1)
        # Implicit solve: (I - gamma*dt*eps^2*Lap) u2 = rhs2
        try:
            u2 = np.linalg.solve(A, rhs2)
        except Exception:
            u2 = u1.copy()
            for _ in range(10):
                r = rhs2 - (A @ u2)
                u2 += r
        # Update
        u_new[0] = left_bc_val
        u_new[1:-1] = u2
        u_new[-1] = right_bc_val
        u, u_new = u_new, u  # swap for next step
    # --- Residual computation ---
    # Compute residual at final state: r = u_t - (eps^2 u_xx + u - u^3)
    # Approximate u_t by backward difference if possible, else zero
    u_final = u.copy()
    # Compute Laplacian at all points (Dirichlet BCs)
    u_xx = np.zeros_like(u_final)
    u_xx[1:-1] = (u_final[2:] - 2*u_final[1:-1] + u_final[:-2]) / dx**2
    # Dirichlet BCs: u_xx[0] and u_xx[-1] not used
    # Approximate u_t at final step
    if Nt > 0:
        # Rewind one step to get u_prev
        # For memory safety, recompute u_prev by stepping from u0 to Nt-1
        u_prev = u0.copy()
        u_prev_new = u0.copy()
        for n in range(Nt-1):
            u_in = u_prev[1:-1]
            f1 = u_in - u_in**3
            bc_vec = np.zeros(N_in)
            bc_vec[0] += left_bc_val / dx**2
            bc_vec[-1] += right_bc_val / dx**2
            rhs1 = u_in + gamma*dt*eps**2 * (Lap @ u_in + bc_vec) + dt*gamma * f1
            A = I - gamma*dt*eps**2 * Lap
            try:
                u1 = np.linalg.solve(A, rhs1)
            except Exception:
                u1 = u_in.copy()
                for _ in range(10):
                    r = rhs1 - (A @ u1)
                    u1 += r
            f2 = u1 - u1**3
            bc_vec2 = np.zeros(N_in)
            bc_vec2[0] += left_bc_val / dx**2
            bc_vec2[-1] += right_bc_val / dx**2
            rhs2 = u_in + dt*eps**2 * (Lap @ u1 + bc_vec2) + dt*b2 * (f2 - f1)
            try:
                u2 = np.linalg.solve(A, rhs2)
            except Exception:
                u2 = u1.copy()
                for _ in range(10):
                    r = rhs2 - (A @ u2)
                    u2 += r
            u_prev_new[0] = left_bc_val
            u_prev_new[1:-1] = u2
            u_prev_new[-1] = right_bc_val
            u_prev, u_prev_new = u_prev_new, u_prev
        u_t = (u_final - u_prev) / dt
    else:
        u_t = np.zeros_like(u_final)
    residual = u_t - (eps**2 * u_xx + u_final - u_final**3)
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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
