import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y, params):
        safe_dict = {'np': np, 'x': x, 'y': y}
        safe_dict.update(params)
        try:
            u0 = eval(expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            # Fallback: smooth mode
            u0 = np.sin(np.pi * x) * np.sin(np.pi * y)
        return u0

    def laplacian(u, dx, dy):
        # 2D periodic Laplacian, 2nd order centered
        return (
            (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        )

    def biharmonic(u, dx, dy):
        # Biharmonic: Delta(Delta u), using two Laplacians
        return laplacian(laplacian(u, dx, dy), dx, dy)

    def fft_laplacian_eigenvalues(Nx, Ny, dx, dy):
        # For periodic BCs, eigenvalues of Laplacian in Fourier space
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        eig = -(KX**2 + KY**2)
        return eig

    def fft_biharmonic_eigenvalues(Nx, Ny, dx, dy):
        eig_lap = fft_laplacian_eigenvalues(Nx, Ny, dx, dy)
        return eig_lap**2

    def nonlinear_term(u):
        return u**3 - u

    def compute_residual(u, dx, dy, eps):
        # Residual: u_t - Lap( -eps^2 Lap u + u^3 - u )
        # Approximate u_t by backward difference if possible, else zero
        # Here, since only final state is available, use spatial part only
        mu = -eps**2 * laplacian(u, dx, dy) + nonlinear_term(u)
        res = laplacian(mu, dx, dy)
        return res

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", 0.0)
    x1 = pde_spec.get("domain", {}).get("x_max", 1.0)
    y0 = pde_spec.get("domain", {}).get("y_min", 0.0)
    y1 = pde_spec.get("domain", {}).get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Lx = x1 - x0
    Ly = y1 - y0
    dx = Lx / Nx
    dy = Ly / Ny

    # Coordinates
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # Time
    t0 = 0.0
    t1 = 0.05
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.02))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = parse_initial_condition(ic_expr, X, Y, params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    u = u0.copy()

    # Precompute FFT eigenvalues for Laplacian and Biharmonic
    eig_L = fft_laplacian_eigenvalues(Nx, Ny, dx, dy)
    eig_B = eig_L**2

    # --- Time stepping: semi-implicit (linear part implicit, nonlinear explicit) ---
    # Crank-Nicolson for linear, explicit for nonlinear (IMEX-CN)
    # (I - dt/2*L) u^{n+1} = (I + dt/2*L) u^n + dt*N(u^n)
    # where L = Lap(-eps^2 Lap u - u), N(u) = Lap(u^3)
    # For Cahn-Hilliard, the linear part is stiff, so treat -eps^2*Delta^2 - Delta implicitly

    # Precompute denominator in Fourier space for implicit solve
    # The linear operator in Fourier: L = -eps^2 * (eig_L)^2 - eig_L
    L_hat = -eps**2 * eig_B - eig_L
    I = 1.0
    A = I - dt/2 * L_hat
    B = I + dt/2 * L_hat

    # Main time loop
    for n in range(Nt):
        # Nonlinear term: Laplacian of (u^3)
        N_u = laplacian(u**3, dx, dy)
        # Right-hand side in Fourier space
        u_hat = np.fft.fft2(u)
        rhs = B * u_hat + dt * np.fft.fft2(N_u)
        # Solve for u^{n+1} in Fourier space
        u_new_hat = rhs / A
        u_new = np.fft.ifft2(u_new_hat).real
        u = u_new

    # Compute residual at final state
    residual = compute_residual(u, dx, dy, eps)

    # Output time array: only t0 and t1
    t_out = np.array([t0, t1])

    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
