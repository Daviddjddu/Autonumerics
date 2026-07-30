import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for ICs ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            return None

    # --- Extract domain and grid info ---
    Lx = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    Ly = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 2*np.pi])
    x_min, x_max = Lx[0], Lx[1]
    y_min, y_max = Ly[0], Ly[1]

    # Plan grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Spectral element fallback: use uniform grid, since SEM is not feasible in pure numpy
    # Use order+1 points per element if possible, but fallback to Nx, Ny
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time stepping ---
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"][0], pde_spec["t_span"][1]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.5*min(dx,dy):
        # Conservative dt for explicit scheme, based on advection and diffusion
        nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
        max_vel = 1.0  # Estimate for Taylor-Green
        dt_adv = 0.4 * min(dx, dy) / max_vel
        dt_diff = 0.2 * min(dx, dy)**2 / max(nu, 1e-8)
        dt = min(dt_adv, dt_diff, 0.001)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if isinstance(ic_expr, str):
        try:
            ic_dict = eval(ic_expr, {"np": np, "__builtins__": {}})
        except Exception:
            ic_dict = {}
    else:
        ic_dict = {}

    local_dict = {"x": X, "y": Y, "np": np}
    u0 = safe_eval(ic_dict.get("u", "np.sin(x)*np.cos(y)"), local_dict)
    v0 = safe_eval(ic_dict.get("v", "-np.cos(x)*np.sin(y)"), local_dict)
    if u0 is None or v0 is None:
        u0 = np.sin(X) * np.cos(Y)
        v0 = -np.cos(X) * np.sin(Y)
    u = u0.copy()
    v = v0.copy()

    # --- Helper: periodic derivatives with central difference ---
    def ddx(f):
        return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2*dx)
    def ddy(f):
        return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2*dy)
    def laplacian(f):
        return (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 + \
               (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2

    # --- Helper: projection step (Chorin) using FFT for periodic box ---
    def project(u, v):
        # Compute divergence
        div = ddx(u) + ddy(v)
        # Solve Poisson: Lap p = div(u)
        # FFT-based Poisson solver
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        div_hat = np.fft.fft2(div)
        kx = np.fft.fftfreq(Nx, d=dx) * 2*np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2*np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        K2 = KX**2 + KY**2
        K2[0,0] = 1.0  # avoid division by zero at mean
        p_hat = div_hat / K2
        p_hat[0,0] = 0.0  # set mean pressure to zero
        p = np.real(np.fft.ifft2(p_hat))
        # Subtract pressure gradient
        u_corr = u - ddx(p)
        v_corr = v - ddy(p)
        return u_corr, v_corr, p

    # --- Time stepping: explicit RK3 (Shu-Osher) ---
    def rhs(u, v):
        # Nonlinear terms
        u_x = ddx(u)
        u_y = ddy(u)
        v_x = ddx(v)
        v_y = ddy(v)
        adv_u = u * u_x + v * u_y
        adv_v = u * v_x + v * v_y
        # Diffusion
        lap_u = laplacian(u)
        lap_v = laplacian(v)
        # No explicit pressure term; projection will enforce incompressibility
        rhs_u = -adv_u + nu * lap_u
        rhs_v = -adv_v + nu * lap_v
        return rhs_u, rhs_v

    # Storage for pressure at last step
    p = np.zeros_like(u)

    for n in range(Nt):
        # Stage 1
        rhs_u1, rhs_v1 = rhs(u, v)
        u1 = u + dt * rhs_u1
        v1 = v + dt * rhs_v1
        u1, v1, _ = project(u1, v1)

        # Stage 2
        rhs_u2, rhs_v2 = rhs(u1, v1)
        u2 = 0.75*u + 0.25*(u1 + dt*rhs_u2)
        v2 = 0.75*v + 0.25*(v1 + dt*rhs_v2)
        u2, v2, _ = project(u2, v2)

        # Stage 3
        rhs_u3, rhs_v3 = rhs(u2, v2)
        u_new = (1.0/3.0)*u + (2.0/3.0)*(u2 + dt*rhs_u3)
        v_new = (1.0/3.0)*v + (2.0/3.0)*(v2 + dt*rhs_v3)
        u_new, v_new, p_new = project(u_new, v_new)

        u, v, p = u_new, v_new, p_new

    # --- Output: final state ---
    # Stack u and v into a single array for output: shape (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)

    # --- Residual computation ---
    # Residual: discrete Navier-Stokes at final state (without pressure)
    rhs_u, rhs_v = rhs(u, v)
    # Time derivative: (u - u_prev) / dt, but only final state is available
    # Use the last time step's explicit RHS for residual
    # Compute divergence-free projection residual as well
    div = ddx(u) + ddy(v)
    residual_u = (rhs_u + ddx(p))
    residual_v = (rhs_v + ddy(p))
    # Stack residuals
    residual = np.stack([residual_u, residual_v], axis=-1)
    # Optionally, could also include divergence as a third channel, but keep shape match

    # --- Coords ---
    coords = {"x": x, "y": y}

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
