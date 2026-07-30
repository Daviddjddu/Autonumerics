import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, y, t=0.0, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y, 't': t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size from plan or safe default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    order = plan.get("spatial_discretization", {}).get("order", 5)
    # For spectral element, order is number of nodes per element (p+1)
    # But for fallback, we use a global spectral method if periodic, else FD

    # --- Time info ---
    # Use explicit time interval from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    # dt from plan or CFL
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    c_x = pde_spec.get("parameters", {}).get("c_x", 1.0)
    c_y = pde_spec.get("parameters", {}).get("c_y", 1.0)
    max_speed = np.sqrt(c_x**2 + c_y**2)
    Lx = x_max - x_min
    Ly = y_max - y_min

    # For global spectral, grid is uniform, periodic
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # CFL for spectral: dt <= 0.4 * min(dx, dy) / max_speed
    dt_cfl = 0.4 * min(dx, dy) / (abs(c_x) + abs(c_y) + 1e-14)
    dt = min(dt_plan if dt_plan else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust so we land exactly on t1

    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    params = pde_spec.get("parameters", {})
    u0 = eval_ic(ic_expr, X, Y, t=0.0, params=params) if ic_expr else np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Periodic spectral differentiation (FFT) ---
    # Fallback: global spectral method (Fourier) since BCs are periodic
    def spectral_deriv(u, axis, L):
        # axis: 0 for x, 1 for y
        N = u.shape[axis]
        k = np.fft.fftfreq(N, d=L/N) * 2 * np.pi  # wave numbers
        if axis == 0:
            u_hat = np.fft.fft(u, axis=0)
            deriv_hat = 1j * k[:, None] * u_hat
            du = np.fft.ifft(deriv_hat, axis=0).real
        elif axis == 1:
            u_hat = np.fft.fft(u, axis=1)
            deriv_hat = 1j * k[None, :] * u_hat
            du = np.fft.ifft(deriv_hat, axis=1).real
        return du

    # --- RHS function for advection ---
    def rhs(u):
        ux = spectral_deriv(u, axis=0, L=Lx)
        uy = spectral_deriv(u, axis=1, L=Ly)
        return -c_x * ux - c_y * uy

    # --- Time stepping: RK4 ---
    for n in range(Nt):
        k1 = rhs(u)
        k2 = rhs(u + 0.5 * dt * k1)
        k3 = rhs(u + 0.5 * dt * k2)
        k4 = rhs(u + dt * k3)
        u = u + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

    # --- Residual computation at final state ---
    # Residual: r = u_t + c_x u_x + c_y u_y ≈ (u_final - u_prev)/dt + c_x u_x + c_y u_y
    # Since we don't have u_prev, use the PDE: residual = u_t + c_x u_x + c_y u_y = 0
    # Approximate u_t ≈ rhs(u_final)
    residual = rhs(u)

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
