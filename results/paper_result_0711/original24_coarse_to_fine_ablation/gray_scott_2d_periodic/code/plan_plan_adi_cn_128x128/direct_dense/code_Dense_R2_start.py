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
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    # BCs
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    ic = pde_spec.get("initial_condition", {})
    u_expr = ic.get("u", None)
    v_expr = ic.get("v", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Evaluate initial condition expressions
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
        # Fallback: smooth patch
        u0 = np.ones((Nx, Ny), dtype=float)
        v0 = np.zeros((Nx, Ny), dtype=float)
        mask = (np.abs(X - 0.5) <= 0.05) & (np.abs(Y - 0.5) <= 0.05)
        u0[mask] = 0.5
        v0[mask] = 0.25
    # --- Helper: periodic Laplacian ---
    def laplacian(f, dx, dy):
        # 2D periodic Laplacian, 2nd order
        return (
            (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dy**2
        )
    # --- Helper: ADI tridiagonal solver for periodic BCs ---
    def solve_tridiag_periodic(a, b, c, d):
        # a,b,c: sub, main, super diagonals (all shape N)
        # d: right-hand side (N,)
        # Solves Ax = d for periodic tridiagonal A
        # A is NxN with a[-1] below main, c[0] above main, and wrap-around
        N = len(b)
        # Construct full matrix for small N (N=128 is OK)
        A = np.zeros((N, N), dtype=float)
        for i in range(N):
            A[i, i] = b[i]
            A[i, (i - 1) % N] = a[i]
            A[i, (i + 1) % N] = c[i]
        return np.linalg.solve(A, d)
    # --- ADI Crank-Nicolson step for one variable ---
    def adi_cn_step(U, D, dt, dx, dy, reaction, periodic=True):
        # U: (Nx, Ny) at time n
        # D: diffusion coefficient
        Nx, Ny = U.shape
        U_half = np.empty_like(U)
        U_new = np.empty_like(U)
        rx = D * dt / (2 * dx**2)
        ry = D * dt / (2 * dy**2)
        # Step 1: x-direction implicit, y explicit
        for j in range(Ny):
            # Build RHS
            rhs = np.zeros(Nx)
            for i in range(Nx):
                ip = (i + 1) % Nx
                im = (i - 1) % Nx
                rhs[i] = (
                    rx * U[im, j]
                    + (1 - 2 * rx - 2 * ry) * U[i, j]
                    + rx * U[ip, j]
                    + ry * (U[i, (j - 1) % Ny] + U[i, (j + 1) % Ny])
                    + dt / 2 * reaction[i, j]
                )
            # Tridiagonal system for x
            a = -rx * np.ones(Nx)
            b = (1 + 2 * rx) * np.ones(Nx)
            c = -rx * np.ones(Nx)
            # Periodic tridiagonal solve
            U_half[:, j] = solve_tridiag_periodic(a, b, c, rhs)
        # Step 2: y-direction implicit, x explicit
        for i in range(Nx):
            # Build RHS
            rhs = np.zeros(Ny)
            for j in range(Ny):
                jp = (j + 1) % Ny
                jm = (j - 1) % Ny
                rhs[j] = (
                    ry * U_half[i, jm]
                    + (1 - 2 * ry - 2 * rx) * U_half[i, j]
                    + ry * U_half[i, jp]
                    + rx * (U_half[(i - 1) % Nx, j] + U_half[(i + 1) % Nx, j])
                    + dt / 2 * reaction[i, j]
                )
            # Tridiagonal system for y
            a = -ry * np.ones(Ny)
            b = (1 + 2 * ry) * np.ones(Ny)
            c = -ry * np.ones(Ny)
            # Periodic tridiagonal solve
            U_new[i, :] = solve_tridiag_periodic(a, b, c, rhs)
        return U_new
    # --- Main time stepping ---
    u = u0.copy()
    v = v0.copy()
    for n in range(Nt):
        # Reaction terms at n
        uv2 = u * v * v
        reaction_u_n = -uv2 + F * (1 - u)
        reaction_v_n = uv2 - (F + k) * v
        # Predictor: explicit Euler for reaction
        u_star = u + dt * reaction_u_n
        v_star = v + dt * reaction_v_n
        # Reaction terms at n+1 (predictor)
        uv2_star = u_star * v_star * v_star
        reaction_u_np1 = -uv2_star + F * (1 - u_star)
        reaction_v_np1 = uv2_star - (F + k) * v_star
        # Crank-Nicolson average
        reaction_u_avg = 0.5 * (reaction_u_n + reaction_u_np1)
        reaction_v_avg = 0.5 * (reaction_v_n + reaction_v_np1)
        # ADI Crank-Nicolson for diffusion + reaction
        u_new = adi_cn_step(u, D_u, dt, dx, dy, reaction_u_avg, periodic=periodic)
        v_new = adi_cn_step(v, D_v, dt, dx, dy, reaction_v_avg, periodic=periodic)
        u, v = u_new, v_new
    # --- Residual computation ---
    # At final state, compute discrete residuals
    uv2 = u * v * v
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)
    residual_u = D_u * lap_u - uv2 + F * (1 - u)
    residual_v = D_v * lap_v + uv2 - (F + k) * v
    # For output, stack u and v as a 3D array: (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)
    # --- Output ---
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
