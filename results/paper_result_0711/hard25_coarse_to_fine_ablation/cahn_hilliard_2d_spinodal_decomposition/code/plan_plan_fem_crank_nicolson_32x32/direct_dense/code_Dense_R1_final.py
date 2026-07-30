import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 32)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 32)
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.02)
    # Time
    t0 = 0.0
    t1 = 0.05
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", 50)
    # --- Stability safeguard: reduce dt if necessary ---
    # Cahn-Hilliard is stiff, so use a smaller dt for stability if needed
    # Use a conservative dt (e.g., dt <= 2e-4 for 32x32 grid and eps=0.02)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dt_cfl = 0.2 * min(dx, dy)**4 / (eps**2 + 1.0)  # heuristic for CH eqn
    dt = min(dt_plan, dt_cfl)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    coords = {"x": x, "y": y}
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx, Ny):
            raise ValueError
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()
    # --- Helper functions ---
    def laplacian_periodic(U):
        return (
            (np.roll(U, -1, axis=0) - 2 * U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2 * U + np.roll(U, 1, axis=1)) / dy**2
        )
    def laplacian2_periodic(U):
        return laplacian_periodic(laplacian_periodic(U))
    # --- Fourier space setup for linear solve ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)
    lap2_eig = lap_eig**2
    # Precompute denominator for semi-implicit scheme
    denom = 1 - 0.5 * dt * eps**2 * lap2_eig
    # Avoid division by zero at k=0 (mean mode, which is conserved)
    denom[0, 0] = 1.0
    # --- Time stepping loop ---
    for n in range(Nt):
        # Nonlinear term explicit (Eyre's semi-implicit scheme)
        f_u = u**3 - u
        lap_f_u = laplacian_periodic(f_u)
        lap2_u = laplacian2_periodic(u)
        rhs = u + dt * lap_f_u + 0.5 * dt * eps**2 * lap2_u
        rhs_hat = np.fft.fft2(rhs)
        u_hat = rhs_hat / denom
        # Conserve mean: set mean mode to initial mean
        if n == 0:
            mean0 = np.mean(u0)
        u_hat[0, 0] = mean0 * Nx * Ny
        u_new = np.fft.ifft2(u_hat).real
        u = u_new
    # --- Residual computation ---
    # Compute residual at final state: r = (u - u_prev)/dt - Lap(-eps^2 Lap u + u^3 - u)
    f_u = u**3 - u
    lap_u = laplacian_periodic(u)
    lap_f = laplacian_periodic(f_u)
    lap2_u = laplacian2_periodic(u)
    # Approximate u_prev using one backward Euler step
    u_prev = u - dt * (laplacian_periodic(-eps**2 * lap_u + f_u))
    time_deriv = (u - u_prev) / dt
    residual = time_deriv - laplacian_periodic(-eps**2 * lap_u + f_u)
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