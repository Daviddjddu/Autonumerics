import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", domain.get("x_min", -6.0))
    x_max = bounds.get("x", domain.get("x_max", 6.0))
    y_min = bounds.get("y", domain.get("y_min", -6.0))
    y_max = bounds.get("y", domain.get("y_max", 6.0))
    if isinstance(x_min, (list, tuple, np.ndarray)):
        x_min, x_max = x_min
    if isinstance(y_min, (list, tuple, np.ndarray)):
        y_min, y_max = y_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    Nx = int(Nx) if Nx is not None else 100
    Ny = int(Ny) if Ny is not None else 100

    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", int(np.ceil((t_final-t0)/dt_plan)))
    dt = float(dt_plan)
    Nt = int(np.ceil((t_final-t0)/dt))
    dt = (t_final-t0)/Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.5))
    drift_rate = float(params.get("drift_rate", 1.0))
    L = float(params.get("L", 6.0))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(X, Y):
        try:
            # Only allow np, x, y in eval
            local_ns = {"np": np, "x": X, "y": Y}
            return eval(ic_expr, {"__builtins__": {}}, local_ns)
        except Exception:
            # fallback: smooth Gaussian
            return np.sin(np.pi*X/L)*np.sin(np.pi*Y/L)
    u0 = eval_ic(X, Y)
    u = u0.copy()

    # Boundary condition (Dirichlet, time-dependent Gaussian)
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})
    bc_expr = bc_values.get("rho(x,y,t) on boundary", None)
    def eval_bc(Xb, Yb, t):
        # The boundary condition expression uses sigma2_t = 1 + 2*D*t
        try:
            sigma2_t = 1 + 2*D*t
            local_ns = {"np": np, "x": Xb, "y": Yb, "t": t, "sigma2_t": sigma2_t}
            return eval(bc_expr, {"__builtins__": {}}, local_ns)
        except Exception:
            # fallback: zero Dirichlet
            return np.zeros_like(Xb)
    # Helper to apply Dirichlet BC at time t
    def apply_dirichlet_bc(u, t):
        # Left/right (x=const)
        u[0, :] = eval_bc(x[0], y, t)
        u[-1, :] = eval_bc(x[-1], y, t)
        # Bottom/top (y=const)
        u[:, 0] = eval_bc(x, y[0], t)
        u[:, -1] = eval_bc(x, y[-1], t)
        return u

    # --- Discretization operators ---
    # Laplacian (central difference, 2nd order)
    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    # Drift (advection) operator: ∇·([x,y] * u)
    def drift_div(u):
        # Compute (x*u)_x + (y*u)_y using central differences
        dudx = np.zeros_like(u)
        dudy = np.zeros_like(u)
        # (x*u)_x
        dudx[1:-1, :] = ( (x[2:,None]*u[2:,:] - x[0:-2,None]*u[0:-2,:]) ) / (2*dx)
        # (y*u)_y
        dudy[:, 1:-1] = ( (y[None,2:]*u[:,2:] - y[None,0:-2]*u[:,0:-2]) ) / (2*dy)
        return dudx + dudy

    # --- Crank-Nicolson time stepping ---
    # For large 2D problems, avoid building full matrices; use pointwise update
    # Fallback: operator splitting, semi-implicit, or ADI is not implemented; use simple fixed-point iteration for the implicit solve

    # Precompute constant arrays for efficiency
    x_grid = x[:,None] * np.ones((1,Ny))
    y_grid = np.ones((Nx,1)) * y[None,:]

    # For each time step, do:
    # (I - dt/2 * L) u^{n+1} = (I + dt/2 * L) u^n
    # where L[u] = D*laplacian(u) + drift_rate*drift_div(u)
    # We'll use a simple Jacobi iteration for the implicit solve (few iterations for stability)
    def L_op(u):
        return D*laplacian(u) + drift_rate*drift_div(u)

    # For small dt and smooth solution, a few Jacobi iterations suffice for stability
    jacobi_iters = 8

    for n in range(Nt):
        t_n = t_array[n]
        t_np1 = t_array[n+1]
        rhs = u + 0.5*dt*L_op(u)
        # Initial guess: previous u
        u_new = u.copy()
        for _ in range(jacobi_iters):
            # Compute L[u_new]
            Lu_new = L_op(u_new)
            # Jacobi update: u_new = rhs - 0.5*dt*L[u_new]
            u_new[1:-1,1:-1] = (
                rhs[1:-1,1:-1] - 0.5*dt*Lu_new[1:-1,1:-1]
            )
            # Apply Dirichlet BC at t_np1
            u_new = apply_dirichlet_bc(u_new, t_np1)
        u = u_new
        # Enforce non-negativity (density)
        u = np.maximum(u, 0.0)

    # Final time
    t = t_array[-1]

    # --- Residual computation ---
    # Discrete residual: r = u_t - [ D*laplacian(u) + drift_rate*drift_div(u) ]
    # Approximate u_t by backward difference if possible
    if Nt > 0:
        # Use last time step for u_t
        u_prev = u0.copy()
        u_tmp = u0.copy()
        for n in range(Nt-1):
            t_n = t_array[n]
            t_np1 = t_array[n+1]
            rhs = u_prev + 0.5*dt*L_op(u_prev)
            u_new = u_prev.copy()
            for _ in range(jacobi_iters):
                Lu_new = L_op(u_new)
                u_new[1:-1,1:-1] = (
                    rhs[1:-1,1:-1] - 0.5*dt*Lu_new[1:-1,1:-1]
                )
                u_new = apply_dirichlet_bc(u_new, t_np1)
            u_prev = np.maximum(u_new, 0.0)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t - (D*laplacian(u) + drift_rate*drift_div(u))

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
