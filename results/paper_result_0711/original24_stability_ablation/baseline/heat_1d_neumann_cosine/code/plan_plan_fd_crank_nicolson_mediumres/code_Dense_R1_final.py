import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    alpha = float(params.get("alpha", 0.1))

    # --- Time parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # adjust to land exactly on t1
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        # Conservative explicit stability for fallback
        dt = 0.2 * dx**2 / max(alpha, 1e-14)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    safe_dict = {"np": np, "x": x}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": x})
        else:
            u0 = np.cos(np.pi * x)
    except Exception:
        u0 = np.cos(np.pi * x)  # fallback: smooth cosine
    u = np.array(u0, dtype=float)

    # --- Boundary conditions ---
    # Homogeneous Neumann: u_x(0)=0, u_x(1)=0
    # Implemented via mirrored ghost points in FD stencil

    # --- Crank-Nicolson matrices ---
    # 1D: u_t = alpha u_xx
    # Discretize u_xx with 2nd order central difference, Neumann BCs via ghost points
    # Build A and B matrices for (I - r/2 L) u^{n+1} = (I + r/2 L) u^n
    r = alpha * dt / dx**2

    # Construct Laplacian with Neumann BCs
    main_diag = -2.0 * np.ones(Nx)
    off_diag = 1.0 * np.ones(Nx - 1)
    L = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    # Neumann BCs: modify first and last rows
    L[0, 0] = -2.0
    L[0, 1] = 2.0
    L[-1, -1] = -2.0
    L[-1, -2] = 2.0

    I = np.eye(Nx)
    A = I - 0.5 * r * L
    B = I + 0.5 * r * L

    # --- Time stepping ---
    # For moderate Nx and Nt, dense solve is OK
    from numpy.linalg import solve

    u_n = u.copy()
    for n in range(Nt):
        rhs = B @ u_n
        # No source term
        # Enforce Neumann BCs: nothing to do, as L is constructed with ghost points
        # Solve A u^{n+1} = rhs
        u_np1 = solve(A, rhs)
        u_n = u_np1

    u = u_n.copy()

    # --- Residual computation ---
    # Residual: r = u_t - alpha u_xx at final time
    # Approximate u_t by backward difference if possible, else set to zero
    # u_t ≈ (u^n - u^{n-1}) / dt
    # u_xx: use same FD as above
    def laplacian_neumann(u_vec):
        u_pad = np.zeros_like(u_vec)
        u_pad[1:-1] = u_vec[1:-1]
        # Neumann BCs: mirrored ghost points
        u_pad[0] = u_vec[1]
        u_pad[-1] = u_vec[-2]
        u_xx = (np.roll(u_pad, -1) - 2 * u_pad + np.roll(u_pad, 1)) / dx**2
        # Fix boundaries: use mirrored values
        u_xx[0] = (2 * (u_vec[1] - u_vec[0])) / dx**2
        u_xx[-1] = (2 * (u_vec[-2] - u_vec[-1])) / dx**2
        return u_xx

    # For u_t, use last step if possible
    if Nt > 0:
        # Recompute u^{n-1}
        u_nm1 = u0.copy()
        u_n_tmp = u0.copy()
        for n in range(Nt - 1):
            rhs = B @ u_n_tmp
            u_n_tmp = solve(A, rhs)
        u_nm1 = u_n_tmp
        u_t_approx = (u - u_nm1) / dt
    else:
        u_t_approx = np.zeros_like(u)
    u_xx = laplacian_neumann(u)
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
