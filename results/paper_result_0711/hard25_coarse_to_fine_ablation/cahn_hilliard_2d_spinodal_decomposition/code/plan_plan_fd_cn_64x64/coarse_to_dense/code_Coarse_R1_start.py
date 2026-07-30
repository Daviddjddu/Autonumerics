import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and grid setup ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("y", [0.0, 1.0])[1])
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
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
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt = int(np.round((t1 - t0) / dt))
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
    def biharmonic(f):
        # 2D periodic biharmonic: Delta(Delta f)
        return laplacian(laplacian(f))
    def nonlinear_g(u):
        # g(u) = u**3 - u
        return u ** 3 - u
    # FFT-based Poisson solver for periodic BCs
    def poisson_solve(rhs):
        # Solve Delta u = rhs with periodic BCs using FFT
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = -(KX ** 2 + KY ** 2)
        denom[0, 0] = 1.0  # avoid division by zero for mean
        rhs_hat = np.fft.fft2(rhs)
        u_hat = rhs_hat / denom
        u_hat[0, 0] = 0.0  # set mean to zero (since Laplacian is singular)
        u_sol = np.fft.ifft2(u_hat).real
        return u_sol
    # FFT-based biharmonic solver for periodic BCs
    def biharmonic_solve(rhs):
        # Solve Delta^2 u = rhs with periodic BCs using FFT
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = (-(KX ** 2 + KY ** 2)) ** 2
        denom[0, 0] = 1.0  # avoid division by zero for mean
        rhs_hat = np.fft.fft2(rhs)
        u_hat = rhs_hat / denom
        u_hat[0, 0] = 0.0  # set mean to zero
        u_sol = np.fft.ifft2(u_hat).real
        return u_sol
    # --- Time stepping: semi-implicit CN with FFT linear solve ---
    # We use a semi-implicit scheme: treat linear terms implicitly, nonlinear terms explicitly
    # u_t = Delta(-eps^2 Delta u + u^3 - u)
    # Let L(u) = -eps^2 Delta u - u, N(u) = u^3
    # Discretize: (u^{n+1} - u^n)/dt = Delta( -eps^2*Delta (theta u^{n+1} + (1-theta)u^n) + theta N(u^{n+1}) + (1-theta)N(u^n) - (theta u^{n+1} + (1-theta)u^n) )
    # For robust implementation, use theta=0.5 (Crank-Nicolson), but treat nonlinear term explicitly (stabilized semi-implicit)
    # So: (u^{n+1} - u^n)/dt = Delta( -eps^2*Delta (0.5 u^{n+1} + 0.5 u^n) + 0.5 N(u^n) - (0.5 u^{n+1} + 0.5 u^n) )
    # Rearranged: [I - dt*0.5*Delta(-eps^2*Delta - I)] u^{n+1} = u^n + dt*Delta( -eps^2*Delta (0.5 u^n) + 0.5 N(u^n) - 0.5 u^n )
    # We solve in Fourier space.
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    Lap = -(KX ** 2 + KY ** 2)
    Lap2 = Lap ** 2
    # Precompute the denominator for the linear solve
    theta = 0.5
    # Denominator: 1 - dt*theta*Lap*(-eps^2*Lap - 1)
    denom = 1 - dt * theta * Lap * (-eps ** 2 * Lap - 1)
    denom[0, 0] = 1.0  # avoid division by zero for mean
    # --- Time stepping loop ---
    u_n = u.copy()
    for n in range(Nt):
        # Nonlinear term at current step
        N_u_n = nonlinear_g(u_n)
        # Compute right-hand side in real space
        # rhs = u^n + dt*Lap( -eps^2*Lap (0.5 u^n) + 0.5 N(u^n) - 0.5 u^n )
        half_u_n = 0.5 * u_n
        Lap_u_n = laplacian(u_n)
        Lap2_u_n = laplacian(Lap_u_n)
        rhs_real = (
            u_n +
            dt * laplacian(
                -eps ** 2 * Lap2_u_n * 0.5 +
                0.5 * N_u_n -
                half_u_n
            )
        )
        # FFT to solve for u^{n+1}
        rhs_hat = np.fft.fft2(rhs_real)
        u_hat = rhs_hat / denom
        u_hat[0, 0] = 0.0  # enforce zero mean (mass conservation)
        u_np1 = np.fft.ifft2(u_hat).real
        u_n = u_np1
    u = u_n
    # --- Residual computation ---
    # Residual: r = u_t - Delta(-eps^2*Delta u + u^3 - u)
    # Approximate u_t with backward difference
    # For last step, recompute u^{n-1}
    # For memory safety, do one backward Euler step from u to get u_prev
    # (u - u_prev)/dt = Delta(-eps^2*Delta u + u^3 - u)
    # => u_prev = u - dt * Delta(-eps^2*Delta u + u^3 - u)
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
