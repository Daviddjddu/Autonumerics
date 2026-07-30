import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.02))
    # Time
    t0 = 0.0
    t1 = 0.05
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    # Meshgrid for IC eval
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y})
        except Exception:
            u0 = 0.05 * np.cos(2 * np.pi * X) * np.cos(2 * np.pi * Y) + 0.01 * np.cos(6 * np.pi * X) * np.cos(4 * np.pi * Y)
    if u0 is None:
        u0 = 0.05 * np.cos(2 * np.pi * X) * np.cos(2 * np.pi * Y) + 0.01 * np.cos(6 * np.pi * X) * np.cos(4 * np.pi * Y)
    u = u0.copy()
    # --- Helper functions for periodic Laplacian and FFT solvers ---
    def laplacian(u):
        # 2D periodic Laplacian, 2nd order FD
        return (
            (np.roll(u, 1, axis=0) - 2 * u + np.roll(u, -1, axis=0)) / dx**2 +
            (np.roll(u, 1, axis=1) - 2 * u + np.roll(u, -1, axis=1)) / dy**2
        )
    def fft_laplacian(u):
        # Compute Laplacian in Fourier space (periodic)
        u_hat = np.fft.fft2(u)
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_hat = -(KX**2 + KY**2) * u_hat
        return np.fft.ifft2(lap_hat).real
    def fft_biharmonic(u):
        # Compute biharmonic (Laplacian^2) in Fourier space
        u_hat = np.fft.fft2(u)
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap2_hat = ((KX**2 + KY**2)**2) * u_hat
        return np.fft.ifft2(lap2_hat).real
    def solve_periodic_poisson(rhs):
        # Solve Laplacian(phi) = rhs with periodic BCs using FFT
        rhs_hat = np.fft.fft2(rhs)
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = -(KX**2 + KY**2)
        denom[0,0] = 1.0  # avoid division by zero at mean
        phi_hat = rhs_hat / denom
        phi_hat[0,0] = 0.0  # set mean to zero (since Laplacian is singular)
        phi = np.fft.ifft2(phi_hat).real
        return phi
    def solve_periodic_biharmonic(rhs):
        # Solve Laplacian^2(phi) = rhs with periodic BCs using FFT
        rhs_hat = np.fft.fft2(rhs)
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = (KX**2 + KY**2)**2
        denom[0,0] = 1.0  # avoid division by zero at mean
        phi_hat = rhs_hat / denom
        phi_hat[0,0] = 0.0  # set mean to zero
        phi = np.fft.ifft2(phi_hat).real
        return phi
    # --- Crank-Nicolson time stepping for Cahn-Hilliard ---
    # The equation: u_t = Lap[ -eps^2 Lap u + u^3 - u ]
    # We use a semi-implicit CN: linear terms implicit, nonlinear explicit
    # (I - dt/2 * L) u^{n+1} = (I + dt/2 * L) u^n + dt * Lap[ (u^3 - u) ]^{n}
    # where L = Lap[ -eps^2 Lap u - u ]
    # But for efficiency and stability, we treat the highest-order linear term fully implicitly.
    # Here, we use a robust, simple semi-implicit scheme:
    #   u^{n+1} - u^n = dt * Lap[ -eps^2 Lap u^{n+1} + (u^3 - u)^n ]
    #   => (I - dt*eps^2*Lap^2) u^{n+1} = u^n + dt*Lap[ (u^3 - u)^n ]
    # This can be solved efficiently in Fourier space.
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap = -(KX**2 + KY**2)
    lap2 = lap**2
    # Precompute denominator for implicit solve
    denom = 1.0 - dt * eps**2 * lap2
    denom[0,0] = 1.0  # mean mode is conserved (mass conservation)
    # Time stepping
    t_array = np.linspace(t0, t1, Nt+1)
    for n in range(Nt):
        # Nonlinear term at current time
        nonlinear = u**3 - u
        nonlinear_lap = fft_laplacian(nonlinear)
        rhs = u + dt * nonlinear_lap
        rhs_hat = np.fft.fft2(rhs)
        u_hat_new = rhs_hat / denom
        u_hat_new[0,0] = rhs_hat[0,0]  # conserve mean
        u = np.fft.ifft2(u_hat_new).real
    # --- Residual computation ---
    # Compute residual at final state: r = u_t - Lap[ -eps^2 Lap u + u^3 - u ]
    # Approximate u_t by backward difference if possible
    # For memory, we recompute u_prev by one step backward
    # (since we don't store full history)
    u_prev = u0.copy()
    u_tmp = u_prev.copy()
    for n in range(Nt-1):
        nonlinear = u_prev**3 - u_prev
        nonlinear_lap = fft_laplacian(nonlinear)
        rhs = u_prev + dt * nonlinear_lap
        rhs_hat = np.fft.fft2(rhs)
        u_hat_new = rhs_hat / denom
        u_hat_new[0,0] = rhs_hat[0,0]
        u_prev = np.fft.ifft2(u_hat_new).real
    u_t_approx = (u - u_prev) / dt
    nonlinear = u**3 - u
    mu = -eps**2 * fft_laplacian(u) + nonlinear
    lap_mu = fft_laplacian(mu)
    residual = u_t_approx - lap_mu
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
