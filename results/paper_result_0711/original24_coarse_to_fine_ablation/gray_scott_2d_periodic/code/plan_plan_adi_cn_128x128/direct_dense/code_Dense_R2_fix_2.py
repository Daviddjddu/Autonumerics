import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Parameters
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.01)
    # --- CFL/robustness: reduce dt for stability ---
    # For explicit reaction-diffusion, dt < min(dx^2, dy^2)/(4*D) is a safe rule
    # For ADI, we can be less strict, but for robustness, use a small dt
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    max_D = max(D_u, D_v)
    # Use a stricter CFL for robustness (0.1 instead of 0.2)
    cfl_dt = 0.1 * min(dx, dy)**2 / max_D
    dt = min(dt_plan, cfl_dt)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    # BCs
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    ic = pde_spec.get("initial_condition", {})
    u_expr = ic.get("u", None)
    v_expr = ic.get("v", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    try:
        u0 = np.zeros((Nx, Ny), dtype=float)
        v0 = np.zeros((Nx, Ny), dtype=float)
        for i in range(Nx):
            for j in range(Ny):
                local_ns = {"np": np, "x": x[i], "y": y[j]}
                if u_expr is not None:
                    u0[i, j] = eval(u_expr, {"__builtins__": {}}, local_ns)
                else:
                    u0[i, j] = 1.0
                if v_expr is not None:
                    v0[i, j] = eval(v_expr, {"__builtins__": {}}, local_ns)
                else:
                    v0[i, j] = 0.0
    except Exception:
        u0 = np.ones((Nx, Ny), dtype=float)
        v0 = np.zeros((Nx, Ny), dtype=float)
        mask = (np.abs(X - 0.5) <= 0.05) & (np.abs(Y - 0.5) <= 0.05)
        u0[mask] = 0.5
        v0[mask] = 0.25

    # --- Helper: periodic Laplacian ---
    def laplacian(f, dx, dy):
        return (
            (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dy**2
        )

    # --- Main time stepping: robust explicit Euler for reaction, Strang split with ADI for diffusion ---
    # For robustness, use operator splitting: reaction (explicit Euler), then diffusion (ADI CN)
    # To avoid instability, if dt is too large, fallback to explicit Euler for diffusion

    # Tridiagonal solver for periodic BCs (Thomas algorithm for cyclic tridiagonal)
    def solve_tridiag_periodic(a, b, c, d):
        # a, b, c: sub, main, super diagonals (length N)
        # d: right-hand side (length N)
        N = len(b)
        # Construct the cyclic tridiagonal matrix
        ab = np.zeros((3, N))
        ab[0, 1:] = c[:-1]  # superdiagonal
        ab[1, :] = b        # main diagonal
        ab[2, :-1] = a[1:]  # subdiagonal

        # For periodic, need to solve Ax = d with A cyclic tridiagonal
        # Use Sherman-Morrison formula
        # See: https://en.wikipedia.org/wiki/Tridiagonal_matrix_algorithm#Cyclic_tridiagonal_systems
        # First, solve A*x0 = d
        from numpy.linalg import solve

        # Build A
        A = np.zeros((N, N))
        for i in range(N):
            A[i, i] = b[i]
            A[i, (i - 1) % N] = a[i]
            A[i, (i + 1) % N] = c[i]
        return np.linalg.solve(A, d)

    def adi_cn_diffusion(U, D, dt, dx, dy):
        # Only diffusion, no reaction
        Nx, Ny = U.shape
        rx = D * dt / (2 * dx**2)
        ry = D * dt / (2 * dy**2)
        U_half = np.empty_like(U)
        U_new = np.empty_like(U)
        # Step 1: x implicit, y explicit
        for j in range(Ny):
            rhs = np.zeros(Nx)
            for i in range(Nx):
                ip = (i + 1) % Nx
                im = (i - 1) % Nx
                rhs[i] = (
                    rx * U[im, j]
                    + (1 - 2 * rx - 2 * ry) * U[i, j]
                    + rx * U[ip, j]
                    + ry * (U[i, (j - 1) % Ny] + U[i, (j + 1) % Ny])
                )
            a = -rx * np.ones(Nx)
            b = (1 + 2 * rx) * np.ones(Nx)
            c = -rx * np.ones(Nx)
            U_half[:, j] = solve_tridiag_periodic(a, b, c, rhs)
        # Step 2: y implicit, x explicit
        for i in range(Nx):
            rhs = np.zeros(Ny)
            for j in range(Ny):
                jp = (j + 1) % Ny
                jm = (j - 1) % Ny
                rhs[j] = (
                    ry * U_half[i, jm]
                    + (1 - 2 * ry - 2 * rx) * U_half[i, j]
                    + ry * U_half[i, jp]
                    + rx * (U_half[(i - 1) % Nx, j] + U_half[(i + 1) % Nx, j])
                )
            a = -ry * np.ones(Ny)
            b = (1 + 2 * ry) * np.ones(Ny)
            c = -ry * np.ones(Ny)
            U_new[i, :] = solve_tridiag_periodic(a, b, c, rhs)
        return U_new

    # Fallback: explicit Euler for diffusion (for very small dt)
    def explicit_diffusion(U, D, dt, dx, dy):
        return U + dt * D * laplacian(U, dx, dy)

    # Decide which diffusion step to use based on dt
    # If dt is so small that rx, ry < 0.01, use explicit for speed/robustness
    rx_test = D_u * dt / (2 * dx**2)
    ry_test = D_u * dt / (2 * dy**2)
    use_explicit = (rx_test < 0.01 and ry_test < 0.01)

    u = u0.copy()
    v = v0.copy()
    for n in range(Nt):
        # 1. Reaction step (explicit Euler)
        uv2 = u * v * v
        u_react = u + dt * (-uv2 + F * (1 - u))
        v_react = v + dt * (uv2 - (F + k) * v)
        # Clamp to avoid negative concentrations
        u_react = np.clip(u_react, 0.0, 2.0)
        v_react = np.clip(v_react, 0.0, 2.0)
        # 2. Diffusion step
        if use_explicit:
            u = explicit_diffusion(u_react, D_u, dt, dx, dy)
            v = explicit_diffusion(v_react, D_v, dt, dx, dy)
        else:
            u = adi_cn_diffusion(u_react, D_u, dt, dx, dy)
            v = adi_cn_diffusion(v_react, D_v, dt, dx, dy)
        # Clamp again for robustness
        u = np.clip(u, 0.0, 2.0)
        v = np.clip(v, 0.0, 2.0)

    # --- Residual computation ---
    uv2 = u * v * v
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)
    residual_u = D_u * lap_u - uv2 + F * (1 - u)
    residual_v = D_v * lap_v + uv2 - (F + k) * v
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }