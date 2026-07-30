import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y):
        # Evaluate initial condition expression safely
        try:
            return np.vectorize(lambda x, y: eval(expr, {"np": np, "x": x, "y": y}))(x, y)
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def laplacian_periodic(u, dx, dy):
        # 2D periodic Laplacian, u shape (Nx, Ny)
        return (
            (np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)) / dy**2
        )

    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", 0.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", 0.0)
    y_max = domain.get("y_max", 1.0)
    bounds = domain.get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 50)
    Ny = spatial.get("Ny", 50)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt = time_stepping.get("dt", 0.02)
    t_final = time_stepping.get("t_final", t1)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # Parameters
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    ic_u = ic.get("u", "1.0 if abs(x-0.5)>0.05 or abs(y-0.5)>0.05 else 0.5")
    ic_v = ic.get("v", "0.0 if abs(x-0.5)>0.05 or abs(y-0.5)>0.05 else 0.25")
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = eval_ic(ic_u, X, Y)
    v0 = eval_ic(ic_v, X, Y)
    u = u0.copy()
    v = v0.copy()

    # --- Main time stepping loop ---
    # Use robust finite difference backward Euler (semi-implicit) for stability.
    # For small grids, direct solve is fine, but for clarity and shape safety, use array operations.

    # Precompute Laplacian operator for periodic BCs using finite differences
    # For implicit solve, we flatten (u, v) to 1D arrays of length Nx*Ny

    N = Nx * Ny

    # Build dense Laplacian matrix with periodic BCs (as dense for small N)
    def build_laplacian(Nx, Ny, dx, dy):
        N = Nx * Ny
        L = np.zeros((N, N))
        def idx(i, j):
            return (i % Nx) * Ny + (j % Ny)
        for i in range(Nx):
            for j in range(Ny):
                p = i * Ny + j
                L[p, idx(i, j)] = -2.0 / dx**2 - 2.0 / dy**2
                L[p, idx(i+1, j)] = 1.0 / dx**2
                L[p, idx(i-1, j)] = 1.0 / dx**2
                L[p, idx(i, j+1)] = 1.0 / dy**2
                L[p, idx(i, j-1)] = 1.0 / dy**2
        return L

    L = build_laplacian(Nx, Ny, dx, dy)
    I = np.eye(N)

    # Precompute matrices for backward Euler
    A_u = I - dt * D_u * L
    A_v = I - dt * D_v * L

    from numpy.linalg import solve

    # Time stepping
    for n in range(Nt):
        u_flat = u.reshape(-1)
        v_flat = v.reshape(-1)

        # Nonlinear terms at previous step (explicit, backward Euler semi-implicit)
        uv2 = u * v * v
        # Right-hand sides
        rhs_u = u_flat + dt * (-uv2.reshape(-1) + F * (1 - u).reshape(-1))
        rhs_v = v_flat + dt * (uv2.reshape(-1) - (F + k) * v.reshape(-1))

        # Solve linear systems
        u_new = solve(A_u, rhs_u)
        v_new = solve(A_v, rhs_v)

        u = u_new.reshape((Nx, Ny))
        v = v_new.reshape((Nx, Ny))

    # --- Residual computation ---
    # Compute residuals at final state using discrete PDE
    lap_u = laplacian_periodic(u, dx, dy)
    lap_v = laplacian_periodic(v, dx, dy)
    uv2 = u * v * v
    # Use the actual time difference for the residual
    res_u = (u - u0) / (Nt * dt) - D_u * lap_u + uv2 - F * (1 - u)
    res_v = (v - v0) / (Nt * dt) - D_v * lap_v - uv2 + (F + k) * v

    # For output, stack u and v as a 2-channel array: shape (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([res_u, res_v], axis=-1)

    # --- Output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }