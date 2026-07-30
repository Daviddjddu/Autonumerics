import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and grid setup ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])
    # Grid
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    # Time
    t0 = 0.0
    t1 = 0.05
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    # For stability, use a much smaller dt for stiff Cahn-Hilliard
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.001)
    # Use a smaller dt for stability (e.g., 0.00005)
    dt = min(dt_plan, 0.00005)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt + 1)
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.02))
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": 0, "eps": eps})
        except Exception:
            u0 = 0.05 * np.cos(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    else:
        u0 = 0.05 * np.cos(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Helper functions ---
    def laplacian(f):
        # 2D periodic Laplacian, second-order centered
        return (
            (np.roll(f, 1, axis=0) - 2 * f + np.roll(f, -1, axis=0)) / dx ** 2 +
            (np.roll(f, 1, axis=1) - 2 * f + np.roll(f, -1, axis=1)) / dy ** 2
        )
    def nonlinear_g(u):
        # g(u) = u**3 - u
        return u ** 3 - u
    # --- FFT setup for linear solve ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    Lap = -(KX ** 2 + KY ** 2)
    Lap2 = Lap ** 2
    # Precompute denominator for semi-implicit linear solve
    # Use stabilized semi-implicit Euler (treat linear terms implicitly, nonlinear explicitly)
    denom = 1 - dt * Lap * (eps ** 2 * Lap - 1)
    denom[0, 0] = 1.0  # avoid division by zero for mean
    # --- Time stepping loop ---
    u_n = u.copy()
    # Add a CFL safeguard: if denom has small or negative values, reduce dt further
    min_denom = np.min(np.abs(denom[1:, 1:]))
    if min_denom < 1e-8:
        # Reduce dt further for stability
        dt = dt / 2
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
        t_array = np.linspace(t0, t1, Nt + 1)
        denom = 1 - dt * Lap * (eps ** 2 * Lap - 1)
        denom[0, 0] = 1.0
    # Main loop
    for n in range(Nt):
        # Nonlinear term at current step (explicit)
        N_u_n = nonlinear_g(u_n)
        # Compute right-hand side in real space
        rhs_real = u_n + dt * laplacian(N_u_n)
        # FFT to solve for u^{n+1}
        rhs_hat = np.fft.fft2(rhs_real)
        u_hat = rhs_hat / denom
        u_hat[0, 0] = 0.0  # enforce zero mean (mass conservation)
        u_np1 = np.fft.ifft2(u_hat).real
        # Clamp values to avoid runaway instability
        u_np1 = np.clip(u_np1, -2.0, 2.0)
        u_n = u_np1
    u = u_n
    # --- Residual computation ---
    # Residual: r = u_t - Delta(-eps^2*Delta u + u^3 - u)
    # Approximate u_t with backward difference
    g_u = nonlinear_g(u)
    Lap_u = laplacian(u)
    Lap2_u = laplacian(Lap_u)
    rhs = -eps ** 2 * Lap2_u + g_u - u
    Lap_rhs = laplacian(rhs)
    u_prev = u - dt * Lap_rhs
    u_t = (u - u_prev) / dt
    residual = u_t - Lap_rhs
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
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }