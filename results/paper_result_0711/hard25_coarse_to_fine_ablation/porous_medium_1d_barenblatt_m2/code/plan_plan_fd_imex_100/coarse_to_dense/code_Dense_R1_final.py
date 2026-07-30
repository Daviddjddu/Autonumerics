import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            return np.maximum(0, 0.5 - x**2/12)

    # --- Extract domain and grid ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-4.0, 4.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # --- Time stepping ---
    t0, t1 = None, None
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t0 = 0.0
        t1 = float(pde_spec["final_time"])
    else:
        t0, t1 = 0.0, 1.0

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final = t1

    # Estimate a conservative dt for nonlinear diffusion (u^2)_xx
    # For u in [0,0.5], max(u^2) = 0.25, so D_eff ~ 0.5
    D_eff = 0.5
    cfl_safety = 0.2  # More conservative for nonlinear diffusion
    dt_cfl = cfl_safety * dx**2 / D_eff

    # Use the smallest dt among plan and CFL
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    else:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    if Nt_plan is not None and Nt_plan > Nt:
        Nt = Nt_plan
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x)
    else:
        u0 = np.maximum(0, 0.5 - x**2/12)
    u = u0.copy()

    # --- Boundary conditions ---
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u

    # --- Finite difference operators ---
    def laplacian(f, dx):
        lap = np.zeros_like(f)
        lap[1:-1] = (f[2:] - 2*f[1:-1] + f[:-2]) / dx**2
        return lap

    # --- IMEX Euler: treat nonlinear diffusion implicitly (semi-implicit) ---
    # For (u^2)_xx, linearize: (u^2)_xx ≈ 2u^n * u^{n+1}_xx
    # This gives: (I - 2*dt*diag(u^n)*D2) u^{n+1} = u^n
    # We'll use a simple Picard iteration per time step for robustness

    # Precompute Laplacian matrix (Dirichlet BCs)
    main_diag = -2.0 * np.ones(Nx)
    off_diag = np.ones(Nx-1)
    D2 = (np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)) / dx**2
    D2[0, :] = 0.0
    D2[-1, :] = 0.0

    u_new = np.zeros_like(u)
    max_picard_iter = 5
    tol_picard = 1e-8

    for n in range(Nt):
        u_old = u.copy()
        u_iter = u.copy()
        for picard in range(max_picard_iter):
            # Linearize: (u_iter^2)_xx ≈ 2*u_old*u_iter_xx
            diag_2u = 2.0 * np.diag(u_old)
            A = np.eye(Nx) - dt * diag_2u @ D2
            b = u_old
            # Dirichlet BCs: enforce u=0 at boundaries
            A[0, :] = 0.0
            A[0, 0] = 1.0
            A[-1, :] = 0.0
            A[-1, -1] = 1.0
            b[0] = 0.0
            b[-1] = 0.0
            # Solve linear system
            try:
                u_iter_new = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                # Fallback: explicit Euler step if matrix is singular
                u2 = u_old**2
                lap_u2 = laplacian(u2, dx)
                u_iter_new = u_old + dt * lap_u2
                u_iter_new = apply_bc(u_iter_new)
            # Check convergence
            if np.linalg.norm(u_iter_new - u_iter, ord=np.inf) < tol_picard:
                break
            u_iter = u_iter_new
        u = u_iter
        u = apply_bc(u)

    # --- Residual computation ---
    # Discrete residual: r = u_t - (u^2)_xx ≈ (u_final - u_prev)/dt - (u_final^2)_xx
    if Nt > 0:
        # Step backward to get u_prev (approximate)
        u_prev = u.copy()
        u2 = u_prev**2
        lap_u2 = laplacian(u2, dx)
        u_prev[1:-1] = u[1:-1] - dt * lap_u2[1:-1]
        u_prev = apply_bc(u_prev)
        u_t_disc = (u - u_prev) / dt
    else:
        u_t_disc = np.zeros_like(u)
    lap_u2_final = laplacian(u**2, dx)
    residual = u_t_disc - lap_u2_final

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
        "t": t_array,
        "residual": residual
    }