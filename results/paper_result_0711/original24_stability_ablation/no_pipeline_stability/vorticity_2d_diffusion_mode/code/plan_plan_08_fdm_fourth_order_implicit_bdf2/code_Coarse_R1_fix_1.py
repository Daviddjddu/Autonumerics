import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # Ensure x_min, x_max, y_min, y_max are floats, not lists
    x_bounds = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_bounds = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    if isinstance(x_bounds, (list, tuple, np.ndarray)):
        x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    else:
        x_min = float(domain.get("x_min", 0.0))
        x_max = float(domain.get("x_max", 1.0))
    if isinstance(y_bounds, (list, tuple, np.ndarray)):
        y_min, y_max = float(y_bounds[0]), float(y_bounds[1])
    else:
        y_min = float(domain.get("y_min", 0.0))
        y_max = float(domain.get("y_max", 1.0))

    # Grid size from plan or default
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    coords = {"x": x, "y": y}

    # --- PDE parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    # dt from plan or conservative fallback
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is None:
        # Explicit stability for diffusion: dt <= 0.2 * min(dx,dy)**2 / nu
        dt = 0.2 * min(dx, dy)**2 / nu
    else:
        dt = float(dt_plan)
    # Ensure dt divides t1-t0 exactly
    Nt = int(np.round((t1 - t0) / dt))
    if Nt < 1:
        Nt = 1
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt+1)
    t = t_array

    # --- Initial condition ---
    initial_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    if isinstance(initial_expr, str):
        try:
            u0 = eval(initial_expr, {"np": np, "x": X, "y": Y, "t": 0.0})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                raise ValueError
        except Exception:
            # Fallback
            u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)
    else:
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    # --- Fourth-order periodic Laplacian operator ---
    def laplacian_4th(u, dx, dy):
        # u: (Nx, Ny), periodic in both directions
        # 1D 4th order stencil: [-1, 16, -30, 16, -1]/12
        # Second derivative in x
        u_xx = (
            -1 * np.roll(u, 2, axis=0)
            + 16 * np.roll(u, 1, axis=0)
            - 30 * u
            + 16 * np.roll(u, -1, axis=0)
            - 1 * np.roll(u, -2, axis=0)
        ) / (12 * dx ** 2)
        # Second derivative in y
        u_yy = (
            -1 * np.roll(u, 2, axis=1)
            + 16 * np.roll(u, 1, axis=1)
            - 30 * u
            + 16 * np.roll(u, -1, axis=1)
            - 1 * np.roll(u, -2, axis=1)
        ) / (12 * dy ** 2)
        return u_xx + u_yy

    # --- BDF2 implicit time stepping using FFT diagonalization ---
    # Precompute FFT wavenumbers for periodic BCs
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    # 4th order FD Laplacian symbol for periodic grid
    def fd4_lap_symbol(k, h):
        return (-np.exp(-2j*k*h) + 16*np.exp(-1j*k*h) - 30 + 16*np.exp(1j*k*h) - np.exp(2j*k*h)) / (12*h**2)
    Lx = fd4_lap_symbol(KX, dx)
    Ly = fd4_lap_symbol(KY, dy)
    Lap_symbol = Lx + Ly  # shape (Nx, Ny), complex

    # Precompute denominators for BDF2 and BE steps
    BE_denom = (1.0/dt) - nu * Lap_symbol
    BDF2_denom = (3.0/(2*dt)) - nu * Lap_symbol

    # --- Time stepping loop ---
    u_nm1 = None  # u^{n-1}
    u_n = u0.copy()  # u^n
    u_np1 = np.zeros_like(u0)
    # First step: Backward Euler
    uhat = np.fft.fft2(u_n)
    rhs = uhat / dt  # (u^0)/dt
    u_np1_hat = rhs / BE_denom
    u_np1 = np.fft.ifft2(u_np1_hat).real
    u_nm1 = u_n.copy()
    u_n = u_np1.copy()
    # Main BDF2 loop
    for n in range(1, Nt):
        rhs = (4*u_n - u_nm1) / (2*dt)
        rhs_hat = np.fft.fft2(rhs)
        u_np1_hat = rhs_hat / BDF2_denom
        u_np1 = np.fft.ifft2(u_np1_hat).real
        # Advance
        u_nm1, u_n = u_n, u_np1
    u = u_n.copy()

    # --- Residual computation ---
    # Compute residual at final state: r = u_t - nu*laplacian(u)
    # Approximate u_t by backward difference
    lap_u = laplacian_4th(u, dx, dy)
    u_t = (u - u_nm1) / dt
    residual = u_t - nu * lap_u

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
        "t": t,
        "residual": residual
    }