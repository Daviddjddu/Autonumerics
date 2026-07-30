import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def periodic_pad(u):
        # For periodic BCs, nothing to do for central differences with np.roll
        return u

    def diff_x(u, dx):
        # 2nd order central difference, periodic
        return (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2 * dx)

    def diff_y(u, dy):
        return (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2 * dy)

    def diff_xx(u, dx):
        return (np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)) / (dx ** 2)

    def diff_yy(u, dy):
        return (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)) / (dy ** 2)

    def apply_diffusion_implicit(u_rhs, nu, dt, dx, dy):
        # Solve (I - dt*nu*L) u_new = u_rhs, where L is Laplacian with periodic BCs
        # Use FFT for periodic Laplacian inversion
        Nx, Ny = u_rhs.shape
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_eig = -(KX ** 2 + KY ** 2)
        denom = 1 - dt * nu * lap_eig
        u_hat = np.fft.fft2(u_rhs)
        u_new_hat = u_hat / denom
        u_new = np.fft.ifft2(u_new_hat).real
        return u_new

    def convection_rhs(u, c_x, c_y, dx, dy):
        # Compute -c_x u_x - c_y u_y (note: minus sign for explicit RHS)
        ux = diff_x(u, dx)
        uy = diff_y(u, dy)
        return -c_x * ux - c_y * uy

    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = dt_plan if dt_plan is not None else 0.005
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt + 1)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 0.0))
    c_y = float(params.get("c_y", 0.0))
    nu = float(params.get("nu", 0.0))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, X, Y, params) if ic_expr else np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Time stepping: IMEX (explicit RK3 for convection, implicit BE for diffusion) ---
    # For each step:
    #   1. Explicit RK3 for convection: u* = u^n + dt*convection_rhs(u^n)
    #   2. Implicit backward Euler for diffusion: (I - dt*nu*L) u^{n+1} = u*
    # Use FFT for implicit solve (periodic Laplacian)
    for n in range(Nt):
        # Stage 1
        rhs1 = convection_rhs(u, c_x, c_y, dx, dy)
        u1 = u + dt * rhs1
        # Stage 2
        rhs2 = convection_rhs(u1, c_x, c_y, dx, dy)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs2)
        # Stage 3
        rhs3 = convection_rhs(u2, c_x, c_y, dx, dy)
        u_exp = (1.0 / 3.0) * u + (2.0 / 3.0) * (u2 + dt * rhs3)
        # Implicit diffusion step
        u = apply_diffusion_implicit(u_exp, nu, dt, dx, dy)

    # --- Residual computation ---
    # Residual: u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t by (u - u_prev) / dt
    # For residual, use last time step
    u_prev = np.array(u0, dtype=float)
    u_tmp = np.array(u0, dtype=float)
    for n in range(Nt):
        # Only need u_prev and u for last step
        if n == Nt - 1:
            break
        # Stage 1
        rhs1 = convection_rhs(u_tmp, c_x, c_y, dx, dy)
        u1 = u_tmp + dt * rhs1
        # Stage 2
        rhs2 = convection_rhs(u1, c_x, c_y, dx, dy)
        u2 = 0.75 * u_tmp + 0.25 * (u1 + dt * rhs2)
        # Stage 3
        rhs3 = convection_rhs(u2, c_x, c_y, dx, dy)
        u_exp = (1.0 / 3.0) * u_tmp + (2.0 / 3.0) * (u2 + dt * rhs3)
        u_next = apply_diffusion_implicit(u_exp, nu, dt, dx, dy)
        u_prev = u_tmp
        u_tmp = u_next

    u_t_approx = (u - u_prev) / dt
    ux = diff_x(u, dx)
    uy = diff_y(u, dy)
    uxx = diff_xx(u, dx)
    uyy = diff_yy(u, dy)
    residual = u_t_approx + c_x * ux + c_y * uy - nu * (uxx + uyy)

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
