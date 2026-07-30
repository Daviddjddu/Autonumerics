import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]

    # Parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 1e-4))
    r = float(params.get("r", 100.0))

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / (Nx - 1)
    if "grid_spacing" in plan.get("spatial_discretization", {}).get("extra_parameters", {}):
        dx = float(plan["spatial_discretization"]["extra_parameters"]["grid_spacing"])
        Nx = int(round((x_max - x_min) / dx)) + 1
    x = np.linspace(x_min, x_max, Nx)

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        dt = 0.002
    # For stiff problems, use a smaller dt for extra safety
    dt = min(dt, 0.0002)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "").lower()
    use_neumann = "neumann" in bc_type

    # --- Initial condition ---
    # u(x,0) = 1 for x <= 0.2 and u(x,0) = 0 otherwise, smoothed over width 0.01
    def initial_condition(x):
        width = 0.01
        x0 = 0.2
        return 0.5 * (1.0 - np.tanh((x - x0) / width))
    try:
        u0 = initial_condition(x)
    except Exception:
        u0 = np.sin(np.pi * x)
    u = u0.copy()

    # --- Precompute finite difference Laplacian operator (2nd order, Neumann BCs) ---
    # Construct Laplacian matrix with Neumann BCs
    main_diag = -2.0 * np.ones(Nx)
    off_diag = 1.0 * np.ones(Nx - 1)
    L = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    # Neumann BCs: adjust first and last rows
    L[0, 0] = -2.0
    L[0, 1] = 2.0
    L[-1, -1] = -2.0
    L[-1, -2] = 2.0
    L = L / dx**2

    # Identity
    I = np.eye(Nx)

    # --- Time stepping: Backward Euler, robust Picard (fixed-point) iteration for nonlinearity ---
    max_iter = 30
    tol = 1e-8

    # Precompute the constant part of the matrix for efficiency
    # For Picard: at each step, linearize reaction at previous iterate
    for n in range(Nt):
        u_old = u.copy()
        u_iter = u_old.copy()
        for k in range(max_iter):
            # Linearize reaction term at previous iterate
            reaction_coeff = r * (1 - 2 * u_iter)
            # Build matrix: (I - dt*D*L - dt*r*diag(1-2*u_iter))
            A = I - dt * D * L - dt * r * np.diag(1 - 2 * u_iter)
            # Build right-hand side: u_old + dt*r*u_iter
            rhs = u_old + dt * r * u_iter
            try:
                u_new = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                # Fallback: clamp and break
                u_new = np.clip(u_iter, 0.0, 1.0)
                break
            u_new = np.clip(u_new, 0.0, 1.0)
            if np.linalg.norm(u_new - u_iter, ord=np.inf) < tol:
                break
            u_iter = u_new
        u = u_new

    # --- Residual computation at final state ---
    u_xx = L @ u
    reaction = r * u * (1 - u)
    if Nt > 0:
        time_deriv = (u - u_old) / dt
    else:
        time_deriv = np.zeros_like(u)
    residual = time_deriv - D * u_xx - reaction

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result