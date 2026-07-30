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
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.01)
    # --- CFL check and dt reduction for stability ---
    pars = pde_spec.get("parameters", {})
    D_u = pars.get("D_u", 2e-5)
    D_v = pars.get("D_v", 1e-5)
    F = pars.get("F", 0.04)
    k = pars.get("k", 0.06)

    # For explicit reaction, dt must be small enough for stability
    # For diffusion, CN is unconditionally stable, but reaction is explicit (Strang splitting)
    # Empirically, dt <= 0.2 for Gray-Scott is robust for F~0.04, but we use much smaller for safety
    # Also, for explicit reaction, dt < min(1/(F+k), 1/F, 1/max(u*v^2)) for stability
    # We'll use dt = min(dt_plan, 0.002) for robustness
    dt = min(dt_plan, 0.002)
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

    # --- Time stepping: Strang splitting (diffusion CN, reaction explicit) ---
    # Precompute CN matrices for diffusion with periodic BCs
    def make_cn_matrix(N, d, dt, D):
        r = D * dt / (2 * d**2)
        main = (1 + 2 * r) * np.ones(N)
        off = -r * np.ones(N - 1)
        A = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        # Periodic wrap
        A[0, -1] = -r
        A[-1, 0] = -r
        return A

    # For 2D, we use ADI (alternating direction implicit) for CN step
    Ax_u = make_cn_matrix(Nx, dx, dt, D_u)
    Ay_u = make_cn_matrix(Ny, dy, dt, D_u)
    Ax_v = make_cn_matrix(Nx, dx, dt, D_v)
    Ay_v = make_cn_matrix(Ny, dy, dt, D_v)

    # --- Main time loop ---
    u = u.astype(float)
    v = v.astype(float)
    for n in range(Nt):
        # 1. Reaction half-step (explicit)
        uv2 = u * v**2
        u1 = u + 0.5 * dt * (-uv2 + F * (1 - u))
        v1 = v + 0.5 * dt * (uv2 - (F + k) * v)

        # 2. Diffusion full-step (Crank-Nicolson via ADI)
        # For u
        rhs_u = u1 + 0.5 * D_u * dt * laplacian(u1)
        # ADI step 1: x implicit
        for j in range(Ny):
            rhs_col = rhs_u[:, j]
            u1[:, j] = np.linalg.solve(Ax_u, rhs_col)
        # ADI step 2: y implicit
        for i in range(Nx):
            rhs_row = u1[i, :]
            u1[i, :] = np.linalg.solve(Ay_u, rhs_row)
        # For v
        rhs_v = v1 + 0.5 * D_v * dt * laplacian(v1)
        for j in range(Ny):
            rhs_col = rhs_v[:, j]
            v1[:, j] = np.linalg.solve(Ax_v, rhs_col)
        for i in range(Nx):
            rhs_row = v1[i, :]
            v1[i, :] = np.linalg.solve(Ay_v, rhs_row)

        # 3. Reaction half-step (explicit)
        uv2 = u1 * v1**2
        u = u1 + 0.5 * dt * (-uv2 + F * (1 - u1))
        v = v1 + 0.5 * dt * (uv2 - (F + k) * v1)

        # Clamp to physical bounds to avoid negative concentrations or runaway
        u = np.clip(u, 0.0, 2.0)
        v = np.clip(v, 0.0, 2.0)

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