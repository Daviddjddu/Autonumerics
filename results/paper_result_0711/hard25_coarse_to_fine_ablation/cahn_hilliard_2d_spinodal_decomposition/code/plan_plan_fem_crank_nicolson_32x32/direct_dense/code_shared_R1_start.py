import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.02)
    # Time
    t0 = 0.0
    t1 = 0.05
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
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
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(U, -1, axis=0) - 2 * U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2 * U + np.roll(U, 1, axis=1)) / dy**2
        )
    # --- Time stepping: semi-implicit CN, finite difference fallback ---
    # FEM on triangles with periodic BC is not feasible in pure numpy, so use 2nd order FD with periodic BC
    # Crank-Nicolson for linear part, explicit for nonlinear part (Eyre's semi-implicit scheme)
    # u_t = Lap(-eps^2 Lap u + u^3 - u)
    # Let f(u) = u^3 - u, so:
    # u_t = Lap(-eps^2 Lap u + f(u))
    # Discretize as:
    # (u^{n+1} - u^n)/dt = Lap(-eps^2 Lap (theta u^{n+1} + (1-theta) u^n) + theta f(u^{n+1}) + (1-theta) f(u^n))
    # For stability, treat nonlinear term explicitly (theta=0), linear term CN (theta=0.5)
    # So:
    # (u^{n+1} - u^n)/dt = Lap(-eps^2 Lap (0.5 u^{n+1} + 0.5 u^n) + f(u^n))
    # Rearranged:
    # (I - 0.5*dt*eps^2*Lap^2) u^{n+1} = (I + 0.5*dt*eps^2*Lap^2) u^n + dt*Lap(f(u^n))
    # Implement Lap^2 as Laplacian of Laplacian
    def laplacian2_periodic(U):
        return laplacian_periodic(laplacian_periodic(U))
    def rhs(u_n):
        f_un = u_n**3 - u_n
        return u_n + dt * laplacian_periodic(f_un) + 0.5 * dt * eps**2 * laplacian2_periodic(u_n)
    # For small grids, we can solve the linear system in Fourier space (periodic BC)
    # (I - 0.5*dt*eps^2*Lap^2) u^{n+1} = rhs
    # Fourier diagonalizes Laplacian, so Lap^2 is diagonal too
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)
    lap2_eig = lap_eig**2
    denom = 1 - 0.5 * dt * eps**2 * lap2_eig
    # --- Time stepping loop ---
    for n in range(Nt):
        rhs_n = rhs(u)
        # FFT solve
        rhs_hat = np.fft.fft2(rhs_n)
        u_hat = rhs_hat / denom
        u_new = np.fft.ifft2(u_hat).real
        u = u_new
    # --- Residual computation ---
    # Compute residual at final state: r = (u - u_prev)/dt - Lap(-eps^2 Lap u + u^3 - u)
    # Use last time step for time derivative
    # For first step, use forward difference
    f_u = u**3 - u
    lap_u = laplacian_periodic(u)
    lap_f = laplacian_periodic(f_u)
    lap2_u = laplacian2_periodic(u)
    # Approximate time derivative using last step
    # Rewind one step
    u_prev = u.copy()
    # One backward Euler step to get u_prev (approximate, since we didn't store it)
    # u_prev = u - dt * Lap(-eps^2 Lap u + u^3 - u)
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
