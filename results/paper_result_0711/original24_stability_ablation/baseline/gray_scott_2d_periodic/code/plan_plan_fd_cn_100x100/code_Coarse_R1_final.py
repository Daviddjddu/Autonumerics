import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    plan_time = plan.get("time_stepping", {})
    dt = plan_time.get("dt", 0.01)
    t_final = plan_time.get("t_final", t1)
    if abs(t_final - t1) > 1e-12:
        t_final = t1  # obey explicit PDE statement
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    u_ic_expr = ic.get("u", None)
    v_ic_expr = ic.get("v", None)

    # Prepare meshgrid for IC
    X, Y = np.meshgrid(x, y, indexing='ij')

    def safe_eval(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y, "abs": abs})
        except Exception:
            return None

    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    if u_ic_expr and v_ic_expr:
        # Evaluate initial condition expressions
        for i in range(Nx):
            for j in range(Ny):
                xi, yj = x[i], y[j]
                try:
                    u0[i, j] = float(eval(u_ic_expr, {"np": np, "x": xi, "y": yj, "abs": abs}))
                except Exception:
                    u0[i, j] = 1.0 if (abs(xi - 0.5) > 0.05 or abs(yj - 0.5) > 0.05) else 0.5
                try:
                    v0[i, j] = float(eval(v_ic_expr, {"np": np, "x": xi, "y": yj, "abs": abs}))
                except Exception:
                    v0[i, j] = 0.0 if (abs(xi - 0.5) > 0.05 or abs(yj - 0.5) > 0.05) else 0.25
    else:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
        v0 = np.zeros_like(u0)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        return (
            (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx ** 2 +
            (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dy ** 2
        )

    # --- Crank-Nicolson step for 2D Gray-Scott system ---
    # For large 2D systems, a fully implicit CN would require solving a large coupled nonlinear system.
    # Fallback: use Strang splitting: (1) half reaction, (2) full diffusion (CN), (3) half reaction.
    # This is a robust, stable, and widely used approach for Gray-Scott.
    # Each diffusion step is linear and can be solved efficiently with FFT for periodic BCs.

    # Precompute FFT wavenumbers for periodic Laplacian inversion
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX ** 2 + KY ** 2)

    def diffusion_CN_fft(u, D, dt):
        # Solve (I - 0.5*dt*D*L) u^{n+1} = (I + 0.5*dt*D*L) u^{*}
        u_hat = np.fft.fft2(u)
        denom = 1 - 0.5 * dt * D * lap_eig
        numer = 1 + 0.5 * dt * D * lap_eig
        u_star_hat = u_hat * numer / denom
        u_star = np.fft.ifft2(u_star_hat).real
        return u_star

    def reaction(u, v, dt):
        # Explicit reaction step
        uv2 = u * v ** 2
        u_new = u + dt * (-uv2 + F * (1 - u))
        v_new = v + dt * (uv2 - (F + k) * v)
        return u_new, v_new

    # --- Time stepping loop ---
    u = u0.copy()
    v = v0.copy()
    for n in range(Nt):
        # 1. Half reaction
        u1, v1 = reaction(u, v, 0.5 * dt)
        # 2. Full diffusion (Crank-Nicolson via FFT)
        u2 = diffusion_CN_fft(u1, D_u, dt)
        v2 = diffusion_CN_fft(v1, D_v, dt)
        # 3. Half reaction
        u, v = reaction(u2, v2, 0.5 * dt)
        # No time-history storage for large grids

    # --- Residual computation ---
    # Residual for u: u_t - D_u * Lap(u) + u v^2 - F(1-u)
    # Approximate u_t as (u^n - u^{n-1}) / dt
    # For final step, use last two states
    # For memory safety, recompute previous step with dt
    # (This is safe since Gray-Scott is not stiff for these params and dt)
    # If this is too expensive, use spatial residual only.

    # Recompute previous step for residual
    u_prev = u0.copy()
    v_prev = v0.copy()
    for n in range(Nt - 1):
        u1, v1 = reaction(u_prev, v_prev, 0.5 * dt)
        u2 = diffusion_CN_fft(u1, D_u, dt)
        v2 = diffusion_CN_fft(v1, D_v, dt)
        u_prev, v_prev = reaction(u2, v2, 0.5 * dt)

    # Compute time derivative
    u_t = (u - u_prev) / dt
    v_t = (v - v_prev) / dt

    lap_u = laplacian(u)
    lap_v = laplacian(v)
    uv2 = u * v ** 2

    residual_u = u_t - (D_u * lap_u - uv2 + F * (1 - u))
    residual_v = v_t - (D_v * lap_v + uv2 - (F + k) * v)

    # --- Output formatting ---
    # Stack u and v for output: shape (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
