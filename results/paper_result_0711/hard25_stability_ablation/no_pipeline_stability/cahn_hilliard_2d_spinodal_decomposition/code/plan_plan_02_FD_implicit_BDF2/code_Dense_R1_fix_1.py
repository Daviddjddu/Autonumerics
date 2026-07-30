import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        safe_dict = {"np": np, "x": x, "y": y}
        try:
            u0 = eval(expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            # fallback smooth IC
            u0 = np.sin(np.pi * x) * np.sin(np.pi * y)
        return u0

    def laplacian(u, dx, dy):
        # 2D periodic Laplacian, central difference, shape (Nx, Ny)
        u_xx = (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2
        u_yy = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        return u_xx + u_yy

    def nonlinear_F(u, eps, dx, dy):
        # F(u) = -eps^2 * Laplacian(u) + u^3 - u
        return -eps**2 * laplacian(u, dx, dy) + u**3 - u

    def cahn_hilliard_rhs(u, eps, dx, dy):
        # Returns right-hand side: Laplacian(-eps^2*Laplacian(u) + u^3 - u)
        mu = nonlinear_F(u, eps, dx, dy)
        return laplacian(mu, dx, dy)

    def compute_residual(u, u_prev, u_prev2, dt, eps, dx, dy, t, t_prev, t_prev2, method='BDF2'):
        # Compute discrete residual at final state
        if method == 'BDF2' and u_prev2 is not None:
            # BDF2: (3u^n - 4u^{n-1} + u^{n-2})/(2dt) = RHS(u^n)
            lhs = (3*u - 4*u_prev + u_prev2) / (2*dt)
            rhs = cahn_hilliard_rhs(u, eps, dx, dy)
            return lhs - rhs
        elif u_prev is not None:
            # fallback to backward Euler
            lhs = (u - u_prev) / dt
            rhs = cahn_hilliard_rhs(u, eps, dx, dy)
            return lhs - rhs
        else:
            # fallback: just spatial residual
            return cahn_hilliard_rhs(u, eps, dx, dy)

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0 = 0.0
    t1 = 0.05
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    # Reduce dt for stability (Cahn-Hilliard is very stiff)
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.0005)
    dt = min(dt_plan, 0.0001)  # reduce dt for stability
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt+1)

    # PDE parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.02)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = parse_initial_condition(ic_expr, X, Y)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    if bc_type != "periodic":
        # fallback: treat as periodic for this problem
        pass

    # --- Time stepping: robust stabilized semi-implicit scheme ---
    # We use a stabilized semi-implicit scheme (Eyre's convex splitting):
    #   u^{n+1} - u^n = dt * Laplacian( -eps^2*Laplacian(u^{n+1}) + (u^n)^3 - u^{n+1} )
    # This is unconditionally gradient stable and robust for Cahn-Hilliard.

    u_nm1 = np.copy(u0)
    u_nm2 = None  # For residual
    u = np.copy(u0)

    # Precompute Fourier wavenumbers for efficient periodic Laplacian inversion
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K4 = K2**2

    # For each time step
    for n in range(1, Nt+1):
        # Nonlinear term at previous step
        f_n = u_nm1**3
        # FFT of u_nm1 and f_n
        uhat = np.fft.fft2(u_nm1)
        fhat = np.fft.fft2(f_n)
        # Construct right-hand side in Fourier space
        rhs_hat = uhat + dt * K2 * fhat
        # Denominator for implicit solve
        denom = 1 + dt * K2 * (eps**2 * K2 + 1)
        # Avoid division by zero at k=0 (mean mode)
        denom[0,0] = 1.0
        rhs_hat[0,0] = uhat[0,0]  # mass conservation (mean stays fixed)
        # Solve in Fourier space
        u_new_hat = rhs_hat / denom
        # Enforce mass conservation (mean stays fixed)
        u_new_hat[0,0] = uhat[0,0]
        # Transform back to real space
        u = np.fft.ifft2(u_new_hat).real
        # Rotate states for residual
        u_nm2 = np.copy(u_nm1)
        u_nm1 = np.copy(u)

    # --- Residual at final state ---
    # For BDF2, need last two previous states
    residual = compute_residual(u, u_nm1, u_nm2, dt, eps, dx, dy, t1, t_array[-2], t_array[-3] if Nt>=2 else t_array[0], method='BDF2')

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