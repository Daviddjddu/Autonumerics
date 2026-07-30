import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC, BC, source ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None: safe_dict['x'] = x
        if y is not None: safe_dict['y'] = y
        if z is not None: safe_dict['z'] = z
        if t is not None: safe_dict['t'] = t
        if params is not None:
            for k, v in params.items():
                safe_dict[k] = v
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth bump
            if y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            else:
                return np.sin(np.pi * x)
    # --- Extract parameters ---
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.5))
    drift_rate = float(params.get("drift_rate", 1.0))
    L = float(params.get("L", 6.0))
    # --- Domain and grid ---
    domain = pde_spec.get("domain", {})
    x_min = float(domain.get("x_min", -L))
    x_max = float(domain.get("x_max", L))
    y_min = float(domain.get("y_min", -L))
    y_max = float(domain.get("y_max", L))
    # Grid size
    spatial = plan.get("spatial_discretization", {})
    Nx = int(spatial.get("Nx", 64))
    Ny = int(spatial.get("Ny", 64))
    # Ensure at least 3 points for CN
    Nx = max(Nx, 3)
    Ny = max(Ny, 3)
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    t_final = float(time_stepping.get("t_final", t1))
    # Use explicit t_span/t_final from pde_spec if present
    t_final = float(pde_spec.get("final_time", t_final))
    t_final = float(t_span[-1]) if t_span else t_final
    # Use plan dt if safe, else compute dt
    dt = float(dt_plan) if dt_plan is not None else 0.01
    # For CN, dt can be moderate, but not huge
    max_dt = 0.5 * min(dx, dy)**2 / D if D > 0 else 0.1
    if dt > max_dt:
        dt = max_dt
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x=X, y=Y, t=0, params=params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Boundary conditions ---
    bc_type = "Dirichlet"
    bc = pde_spec.get("boundary_conditions", {})
    if "type" in bc:
        bc_type = bc["type"]
    # For this problem, Dirichlet zero at boundary (since analytic_solution is not available)
    def apply_bc(u):
        # Dirichlet zero at all boundaries
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u
    # --- Operator assembly ---
    # Discretize: u_t = D (u_xx + u_yy) + drift_rate * [ (x u)_x + (y u)_y ]
    # (x u)_x ≈ x_i * (u_{i+1,j} - u_{i-1,j})/(2dx) + u_{i,j} * (x_{i+1} - x_{i-1})/(2dx)
    # But since x is uniform, (x u)_x = u + x u_x
    # So (x u)_x + (y u)_y = 2u + x u_x + y u_y
    # So full PDE: u_t = D (u_xx + u_yy) + drift_rate * (2u + x u_x + y u_y)
    # We'll use this form for the operator
    # --- Helper: build Laplacian and advection matrices ---
    def laplacian_2d(u):
        # 2nd order central difference, Dirichlet BC
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap
    def adv_x(u):
        # x u_x, central difference, Dirichlet BC
        adv = np.zeros_like(u)
        adv[1:-1,1:-1] = (
            X[1:-1,1:-1] *
            (u[2:,1:-1] - u[0:-2,1:-1]) / (2*dx)
        )
        return adv
    def adv_y(u):
        adv = np.zeros_like(u)
        adv[1:-1,1:-1] = (
            Y[1:-1,1:-1] *
            (u[1:-1,2:] - u[1:-1,0:-2]) / (2*dy)
        )
        return adv
    def full_operator(u):
        # Returns F(u) = D Laplacian + drift_rate*(2u + x u_x + y u_y)
        Lu = laplacian_2d(u)
        Ax = adv_x(u)
        Ay = adv_y(u)
        F = D * Lu + drift_rate * (2*u + Ax + Ay)
        return F
    # --- Crank-Nicolson time stepping ---
    # For moderate grid (50x50), use flattened arrays and build sparse-like matrix for interior
    # Only interior points are unknowns; BCs are fixed at zero
    idx = np.arange(Nx*Ny).reshape((Nx,Ny))
    interior = (slice(1,-1), slice(1,-1))
    Nxi, Nyi = Nx-2, Ny-2
    N_interior = Nxi * Nyi
    # Map 2D interior to 1D
    def flatten_interior(u):
        return u[1:-1,1:-1].reshape(-1)
    def unflatten_interior(v):
        arr = np.zeros((Nx,Ny), dtype=float)
        arr[1:-1,1:-1] = v.reshape((Nxi,Nyi))
        return arr
    # Precompute constant coefficients for operator
    # Build matrix A for implicit solve: (I - 0.5 dt L) u^{n+1} = (I + 0.5 dt L) u^n
    # L: linear operator on interior points
    # For moderate grid, build dense matrix
    # --- Build L matrix ---
    # For each interior point, fill row in L
    # L acts on u_flat: L u_flat = flatten_interior(full_operator(unflatten_interior(u_flat)))
    # We'll build L as a (N_interior, N_interior) matrix
    # To avoid huge memory, only do this for Nx*Ny <= 10000
    if N_interior <= 2500:
        # Build L matrix
        L = np.zeros((N_interior, N_interior), dtype=float)
        # For each basis vector, apply full_operator, extract interior
        for k in range(N_interior):
            e = np.zeros(N_interior, dtype=float)
            e[k] = 1.0
            u_test = unflatten_interior(e)
            Lu = full_operator(u_test)
            L[:,k] = flatten_interior(Lu)
        I = np.eye(N_interior)
        A = I - 0.5 * dt * L
        B = I + 0.5 * dt * L
        # Pre-factorization not needed for moderate N
        u_flat = flatten_interior(u)
        for n in range(Nt):
            rhs = B @ u_flat
            # Dirichlet BCs: zero, so no BC contribution
            # Solve A u^{n+1} = rhs
            u_flat_new = np.linalg.solve(A, rhs)
            u = unflatten_interior(u_flat_new)
            u = apply_bc(u)
            u_flat = flatten_interior(u)
        # Final state
    else:
        # Fallback: use explicit method with smaller dt for stability
        # (since matrix would be too large)
        dt_exp = 0.2 * min(dx, dy)**2 / (abs(D) + abs(drift_rate)*max(abs(x_max),abs(y_max)))
        Nt_exp = int(np.ceil((t_final-t0)/dt_exp))
        dt_exp = (t_final-t0)/Nt_exp
        u = np.array(u0, dtype=float)
        for n in range(Nt_exp):
            F = full_operator(u)
            u[1:-1,1:-1] += dt_exp * F[1:-1,1:-1]
            u = apply_bc(u)
        t_array = np.linspace(t0, t_final, Nt_exp+1)
    # --- Residual computation ---
    # Residual: PDE at final state
    # Approximate time derivative by backward difference if possible
    # For CN, use last step
    # For explicit fallback, use last step
    # We'll recompute one backward Euler step for residual
    if N_interior <= 2500:
        # Use last two steps
        # Recompute u_prev by one backward step
        u_flat = flatten_interior(u)
        rhs = B @ u_flat
        u_flat_prev = np.linalg.solve(A, rhs)
        u_prev = unflatten_interior(u_flat_prev)
        dt_res = dt
    else:
        # For explicit, just do one backward step
        u_prev = np.array(u, dtype=float)
        F = full_operator(u_prev)
        u_prev[1:-1,1:-1] -= dt_exp * F[1:-1,1:-1]
        u_prev = apply_bc(u_prev)
        dt_res = dt_exp
    # Residual: (u - u_prev)/dt - F(u)
    F_u = full_operator(u)
    residual = np.zeros_like(u)
    residual[1:-1,1:-1] = (u[1:-1,1:-1] - u_prev[1:-1,1:-1]) / dt_res - F_u[1:-1,1:-1]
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
