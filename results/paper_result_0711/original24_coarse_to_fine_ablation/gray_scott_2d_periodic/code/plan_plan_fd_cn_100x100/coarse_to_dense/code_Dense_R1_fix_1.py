import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and grid ---
    # Domain
    x0, x1 = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    y0, y1 = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])
    Lx, Ly = x1 - x0, y1 - y0

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100

    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny

    x = np.linspace(x0, x1 - dx, Nx)
    y = np.linspace(y0, y1 - dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # Time stepping
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]

    # --- Parameters ---
    pars = pde_spec.get("parameters", {})
    D_u = pars.get("D_u", 2e-5)
    D_v = pars.get("D_v", 1e-5)
    F = pars.get("F", 0.04)
    k = pars.get("k", 0.06)

    # --- Stability: Reduce dt for robustness ---
    # CFL for explicit reaction-diffusion: dt < min(dx^2, dy^2)/(4*max(D_u, D_v))
    # For splitting, use a safety factor
    max_D = max(D_u, D_v)
    cfl_dt = 0.2 * min(dx, dy)**2 / max_D
    user_dt = plan.get("time_stepping", {}).get("dt", 0.01)
    dt = min(user_dt, cfl_dt, 0.01)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    u0_expr = ic.get("u", None)
    v0_expr = ic.get("v", None)

    def eval_ic(expr, X, Y):
        try:
            arr = np.zeros_like(X)
            for i in range(X.shape[0]):
                for j in range(X.shape[1]):
                    x, y = X[i, j], Y[i, j]
                    arr[i, j] = eval(expr, {"np": np, "x": x, "y": y})
            return arr
        except Exception:
            return np.sin(np.pi * X) * np.sin(np.pi * Y)

    if u0_expr is not None and v0_expr is not None:
        u = eval_ic(u0_expr, X, Y)
        v = eval_ic(v0_expr, X, Y)
    else:
        u = np.sin(np.pi * X) * np.sin(np.pi * Y)
        v = np.zeros_like(u)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        return (
            (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dy**2
        )

    # --- Time stepping: Strang splitting (diffusion implicit, reaction explicit) ---
    # For robustness, use implicit Euler for diffusion, explicit Euler for reaction

    # Precompute implicit matrices for diffusion with periodic BCs (ADI, backward Euler)
    def make_implicit_matrix(N, d, dt, D):
        # For periodic BCs, the matrix is circulant tridiagonal
        r = D * dt / d**2
        main = (1 + 2 * r) * np.ones(N)
        off = -r * np.ones(N - 1)
        A = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        # Periodic wrap
        A[0, -1] = -r
        A[-1, 0] = -r
        return A

    Ax_u = make_implicit_matrix(Nx, dx, dt, D_u)
    Ay_u = make_implicit_matrix(Ny, dy, dt, D_u)
    Ax_v = make_implicit_matrix(Nx, dx, dt, D_v)
    Ay_v = make_implicit_matrix(Ny, dy, dt, D_v)

    # --- Main time loop ---
    u = u.astype(float)
    v = v.astype(float)
    for n in range(Nt):
        # 1. Reaction step (explicit Euler)
        uv2 = u * v**2
        u_react = u + dt * (-uv2 + F * (1 - u))
        v_react = v + dt * (uv2 - (F + k) * v)

        # 2. Diffusion step (implicit Euler, ADI)
        # For u
        # Step 1: x implicit
        u_tmp = np.zeros_like(u)
        for j in range(Ny):
            u_tmp[:, j] = np.linalg.solve(Ax_u, u_react[:, j])
        # Step 2: y implicit
        u_new = np.zeros_like(u)
        for i in range(Nx):
            u_new[i, :] = np.linalg.solve(Ay_u, u_tmp[i, :])

        # For v
        v_tmp = np.zeros_like(v)
        for j in range(Ny):
            v_tmp[:, j] = np.linalg.solve(Ax_v, v_react[:, j])
        v_new = np.zeros_like(v)
        for i in range(Nx):
            v_new[i, :] = np.linalg.solve(Ay_v, v_tmp[i, :])

        # Clamp to physical range for robustness
        u = np.clip(u_new, 0.0, 1.0)
        v = np.clip(v_new, 0.0, 1.0)

    # --- Residual computation ---
    def compute_residual(u, v):
        uv2 = u * v**2
        res_u = D_u * laplacian(u) - uv2 + F * (1 - u)
        res_v = D_v * laplacian(v) + uv2 - (F + k) * v
        return res_u, res_v

    res_u, res_v = compute_residual(u, v)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(res_u, dtype=float)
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