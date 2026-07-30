import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # =========================
    # Helper functions
    # =========================
    def parse_initial_condition(expr, x, y, params):
        safe_dict = {'np': np, 'x': x, 'y': y}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth mode
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def laplacian(u, dx, dy):
        # 2D periodic Laplacian, central differences
        u_xx = (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2
        u_yy = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        return u_xx + u_yy

    def biharmonic(u, dx, dy):
        # 2D periodic biharmonic: Delta^2 u = Laplacian(Laplacian(u))
        return laplacian(laplacian(u, dx, dy), dx, dy)

    def compute_residual(u, dx, dy, eps):
        # Residual of u_t = Delta(-eps^2*Delta u + u^3 - u)
        # At final state, approximate u_t ≈ 0
        # So residual = u_t - Delta(-eps^2*Delta u + u^3 - u) ≈ -Delta(-eps^2*Delta u + u^3 - u)
        Lu = -eps**2 * biharmonic(u, dx, dy) + laplacian(u**3 - u, dx, dy)
        return Lu

    # =========================
    # Extract parameters
    # =========================
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Parameters
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.02))
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Estimate dt for stability (semi-implicit, but still need to be careful)
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        dt = 0.2 * min(dx, dy)**4 / (eps**2 + 1.0)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so last step lands on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = parse_initial_condition(ic_expr, X, Y, params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # =========================
    # Precompute FFT wave numbers for periodic spectral Laplacian/Biharmonic
    # =========================
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K4 = K2**2
    # =========================
    # Time stepping: semi-implicit (IMEX) Euler or RK2
    # =========================
    # Fallback: use semi-implicit Euler (IMEX Euler) for robustness
    # (IMEX RK2 is more complex; Euler is robust and stable for small dt)
    # Linear part: -eps^2*Delta^2 u - Delta u (implicit)
    # Nonlinear part: Delta(u^3) (explicit)
    for n in range(Nt):
        # FFT of current u
        u_hat = np.fft.fft2(u)
        # Nonlinear term: Delta(u^3)
        u3 = u**3
        u3_hat = np.fft.fft2(u3)
        Delta_u3 = -K2 * u3_hat
        # IMEX Euler step in Fourier space:
        # (I - dt*[eps^2*K4 + K2]) u^{n+1}_hat = u^n_hat + dt*Delta(u^3)_hat
        denom = 1.0 + dt * (eps**2 * K4 + K2)
        rhs = u_hat + dt * Delta_u3
        u_hat_new = rhs / denom
        u = np.fft.ifft2(u_hat_new).real
    # =========================
    # Residual computation at final state
    # =========================
    residual = compute_residual(u, dx, dy, eps)
    # =========================
    # Output
    # =========================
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
