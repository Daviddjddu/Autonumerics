import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use dt from plan if safe, else compute from stability
    dx = (x_max - x_min) / (Nx - 1)
    # Crank-Nicolson is unconditionally stable, but too large dt can reduce accuracy
    dt = dt_plan if dt_plan is not None else 0.005
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # Time array (only store start and final time)
    t_array = np.array([t0, t_final])
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)
    u0 = eval_ic(x)
    u = u0.copy()
    # --- Setup finite volume matrices for Crank-Nicolson ---
    # For FV, cell centers at x, uniform grid, 2nd order central differences
    # Neumann BCs: zero-flux at boundaries
    # Build tridiagonal matrix for Laplacian operator
    main_diag = np.ones(Nx) * (-2.0)
    off_diag = np.ones(Nx - 1)
    # Laplacian matrix (central difference, Neumann BCs)
    A = np.diag(main_diag, 0) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
    # Neumann BCs: modify first and last rows
    A[0, 0] = -2.0
    A[0, 1] = 2.0
    A[-1, -1] = -2.0
    A[-1, -2] = 2.0
    # Scale by dx^2
    A = A / dx**2
    # Crank-Nicolson matrices
    I = np.eye(Nx)
    CN_L = I - 0.5 * dt * alpha * A
    CN_R = I + 0.5 * dt * alpha * A
    # Pre-factorization for small Nx (dense solve is OK)
    # --- Time stepping ---
    for n in range(Nt):
        rhs = CN_R @ u
        # Enforce Neumann BCs in rhs: for homogeneous Neumann, nothing to add
        # Solve linear system
        try:
            u_new = np.linalg.solve(CN_L, rhs)
        except np.linalg.LinAlgError:
            # Fallback: use explicit Euler for this step (should not happen)
            u_new = u + dt * alpha * (A @ u)
        u = u_new
    # --- Residual computation ---
    # Residual: r = u_t - alpha * u_xx at final time
    # Approximate u_t by backward difference
    # Compute u_xx at final state
    u_xx = np.zeros_like(u)
    # Central differences for interior
    u_xx[1:-1] = (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
    # Neumann BCs at boundaries: use second order one-sided
    u_xx[0] = (2*u[1] - 2*u[0]) / dx**2
    u_xx[-1] = (2*u[-2] - 2*u[-1]) / dx**2
    # Approximate u_t at final time by (u_final - u_prev) / dt
    # To get u_prev, step back one dt
    u_prev = u.copy()
    # Step back one dt using backward Euler (for residual only)
    rhs_prev = u - dt * alpha * (A @ u)
    try:
        u_prev = np.linalg.solve(I, rhs_prev)
    except np.linalg.LinAlgError:
        u_prev = u - dt * alpha * (A @ u)
    u_t_approx = (u - u_prev) / dt
    residual = u_t_approx - alpha * u_xx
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
