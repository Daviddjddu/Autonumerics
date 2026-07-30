import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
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

    # PDE parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 1e-4))
    r = float(params.get("r", 100.0))

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    plan_time = plan.get("time_stepping", {})
    dt = plan_time.get("dt", None)
    if dt is None:
        # Backward Euler is unconditionally stable, but keep dt reasonable for accuracy
        dt = 0.002
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "").lower()
    use_neumann = "neumann" in bc_type

    # Initial condition: "u(x,0) = 1 for x <= 0.2 and u(x,0) = 0 otherwise, smoothed over width 0.01"
    # We'll use a smooth transition using a tanh function
    def initial_condition(x):
        # Smooth transition at x=0.2, width=0.01
        width = 0.01
        return 0.5 * (1.0 - np.tanh((x - 0.2) / width))

    try:
        u0 = initial_condition(x)
    except Exception:
        # Fallback: smooth bump
        u0 = np.sin(np.pi * x)

    u = u0.copy()

    # --- Precompute Laplacian matrix with Neumann BCs ---
    # 2nd order central difference, homogeneous Neumann BCs
    main_diag = -2.0 * np.ones(Nx)
    off_diag = 1.0 * np.ones(Nx - 1)
    Lap = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    # Neumann BCs: modify first and last rows
    Lap[0, 0] = -2.0
    Lap[0, 1] = 2.0
    Lap[-1, -1] = -2.0
    Lap[-1, -2] = 2.0
    Lap = Lap / dx**2

    # For backward Euler: (I - dt*D*Lap) u^{n+1} = u^n + dt*r*u^{n+1}*(1-u^{n+1})
    # This is nonlinear due to the reaction term, so we use Newton's method at each step

    I = np.eye(Nx)

    max_newton_iter = 20
    newton_tol = 1e-8

    # Time stepping
    for n in range(Nt):
        u_old = u.copy()
        # Newton iteration for implicit step
        u_new = u_old.copy()
        for k in range(max_newton_iter):
            # Residual: F(u_new) = (I - dt*D*Lap) u_new - u_old - dt*r*u_new*(1-u_new)
            F = (I - dt * D * Lap) @ u_new - u_old - dt * r * u_new * (1 - u_new)
            # Jacobian: J = (I - dt*D*Lap) - dt*r*(1 - 2*u_new) * diag
            J = (I - dt * D * Lap) - dt * r * np.diag(1 - 2 * u_new)
            # Solve J * delta = -F
            try:
                delta = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # Fallback: break Newton, use previous u_new
                break
            u_new = u_new + delta
            if np.linalg.norm(delta, np.inf) < newton_tol:
                break
        u = u_new
        # Enforce physical bounds (0 <= u <= 1)
        u = np.clip(u, 0.0, 1.0)

    # --- Residual computation at final state ---
    # Compute residual of PDE at final state:
    # res = (u_final - u_old)/dt - D*u_xx - r*u*(1-u)
    # For time derivative, use backward difference if possible
    # We'll do one backward Euler step from u_old to u, so use that
    u_xx = Lap @ u
    residual = (u - u_old) / dt - D * u_xx - r * u * (1 - u)

    # Output
    coords = {"x": x}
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
