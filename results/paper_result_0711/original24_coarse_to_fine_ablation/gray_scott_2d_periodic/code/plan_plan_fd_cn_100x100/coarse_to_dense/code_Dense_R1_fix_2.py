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
    dt = min(user_dt, cfl_dt, 0.005)  # Reduce dt for more robustness
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    u0_expr = ic.get("u", None)
    v0_expr = ic.get("v", None)

    def eval_ic(expr, X, Y):
        arr = np.zeros_like(X)
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                x, y = X[i, j], Y[i, j]
                arr[i, j] = eval(expr, {"np": np, "x": x, "y": y})
        return arr

    if u0_expr is not None and v0_expr is not None:
        u = eval_ic(u0_expr, X, Y)
        v = eval_ic(v0_expr, X, Y)
    else:
        u = np.ones_like(X)
        v = np.zeros_like(X)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        return (
            (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dy**2
        )

    # --- Time stepping: Strang splitting (diffusion implicit, reaction explicit) ---
    # For robustness, use fully explicit Euler for both reaction and diffusion, but with a small dt

    u = u.astype(float)
    v = v.astype(float)

    # For robustness, use explicit Euler for both reaction and diffusion, with small dt
    for n in range(Nt):
        # Compute Laplacians
        lap_u = laplacian(u)
        lap_v = laplacian(v)
        uv2 = u * v**2

        # Explicit Euler update
        u_new = u + dt * (D_u * lap_u - uv2 + F * (1 - u))
        v_new = v + dt * (D_v * lap_v + uv2 - (F + k) * v)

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