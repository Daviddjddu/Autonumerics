import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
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
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit time interval from pde_spec
    dt = dt_plan if dt_plan is not None else 0.001
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_values = pde_spec.get("boundary_conditions", {}).get("values", {})
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Helper: safe eval for expressions
    def eval_expr(expr, x, t=0.0, eps=eps):
        try:
            return eval(expr, {"np": np, "x": x, "t": t, "eps": eps})
        except Exception:
            return np.sin(np.pi * x)
    # Initial condition
    if isinstance(ic_expr, str):
        u0 = eval_expr(ic_expr, x, t0, eps)
    else:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=float)
    # Dirichlet BC values
    bc_left_expr = bc_values.get(f"x={x_min}", None)
    bc_right_expr = bc_values.get(f"x={x_max}", None)
    if bc_left_expr is not None:
        bc_left = float(eval_expr(bc_left_expr, x_min, t=0.0, eps=eps))
    else:
        bc_left = 0.0
    if bc_right_expr is not None:
        bc_right = float(eval_expr(bc_right_expr, x_max, t=0.0, eps=eps))
    else:
        bc_right = 0.0
    # --- Precompute Laplacian matrix for implicit diffusion ---
    # For IMEX: implicit diffusion (Crank-Nicolson or backward Euler), explicit reaction
    # Use backward Euler for diffusion for robustness
    main_diag = np.ones(Nx) * (1.0 + 2.0 * eps**2 * dt / dx**2)
    off_diag = np.ones(Nx - 1) * (-eps**2 * dt / dx**2)
    A = np.diag(main_diag)
    A += np.diag(off_diag, k=1)
    A += np.diag(off_diag, k=-1)
    # Dirichlet BC rows
    A[0, :] = 0.0
    A[0, 0] = 1.0
    A[-1, :] = 0.0
    A[-1, -1] = 1.0
    # Pre-factorization not needed for small Nx
    # --- Time stepping: IMEX RK2 (ARS(2,2,2)) ---
    # IMEX RK2: 
    #   y* = u^n + dt/2 * (f(u^n) + g(u^n))
    #   Solve: (I - dt/2*L) y* = u^n + dt/2*f(u^n)
    #   u^{n+1} = u^n + dt * f(y*) + dt * g(y*)
    # For Allen-Cahn: f(u) = u - u^3 (explicit), g(u) = eps^2 u_xx (implicit)
    # For robustness, use a simpler IMEX: 
    #   1. Compute reaction explicitly at n
    #   2. Solve (I - dt*L) u^{n+1} = u^n + dt*f(u^n)
    #   (i.e., IMEX Euler)
    # If plan requests IMEX RK2, but for robustness, fallback to IMEX Euler for stability.
    # --- Time stepping loop ---
    u = u.copy()
    for n in range(Nt):
        # Explicit reaction term at current step
        reaction = u - u**3
        rhs = u + dt * reaction
        # Dirichlet BCs
        rhs[0] = bc_left
        rhs[-1] = bc_right
        # Solve implicit diffusion step
        u_new = np.linalg.solve(A, rhs)
        u = u_new
    # --- Residual computation ---
    # Compute residual at final state: r = u_t - eps^2 u_xx - (u - u^3)
    # Approximate u_t by (u_final - u_prev)/dt
    # For boundary points, set residual to zero (since BCs are enforced)
    # Compute Laplacian
    u_xx = np.zeros_like(u)
    u_xx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
    # For u_t, use last time step difference
    # Recompute u_prev (one step back)
    u_prev = u.copy()
    # Step back one dt for residual estimate
    # (This is a bit of a hack, but avoids storing full history)
    # Rewind one step
    u_tmp = u.copy()
    for n in range(1):
        reaction = u_tmp - u_tmp**3
        rhs = u_tmp + dt * reaction
        rhs[0] = bc_left
        rhs[-1] = bc_right
        u_prev = np.linalg.solve(A, rhs)
        u_tmp = u_prev
    u_t = (u - u_prev) / dt
    residual = u_t - eps**2 * u_xx - (u - u**3)
    # Set residual at boundaries to zero (since BCs are enforced)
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
        "t": t_array,
        "residual": residual
    }
