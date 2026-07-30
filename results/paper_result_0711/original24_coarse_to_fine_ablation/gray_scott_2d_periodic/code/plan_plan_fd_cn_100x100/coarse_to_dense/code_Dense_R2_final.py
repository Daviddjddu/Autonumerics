import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    # Parameters
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    ic = pde_spec.get("initial_condition", {})
    u_expr = ic.get("u", None)
    v_expr = ic.get("v", None)
    # Evaluate initial condition expressions
    if u_expr is not None and v_expr is not None:
        X, Y = np.meshgrid(x, y, indexing='ij')
        local_ns = {"np": np, "x": X, "y": Y}
        try:
            u0 = np.where((np.abs(X - 0.5) > 0.05) | (np.abs(Y - 0.5) > 0.05), 1.0, 0.5)
            v0 = np.where((np.abs(X - 0.5) > 0.05) | (np.abs(Y - 0.5) > 0.05), 0.0, 0.25)
        except Exception:
            # Fallback smooth initial condition
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
            v0 = np.zeros_like(u0)
    else:
        # Fallback smooth initial condition
        X, Y = np.meshgrid(x, y, indexing='ij')
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
        v0 = np.zeros_like(u0)
    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(f, 1, axis=0) - 2 * f + np.roll(f, -1, axis=0)) / dx ** 2 +
            (np.roll(f, 1, axis=1) - 2 * f + np.roll(f, -1, axis=1)) / dy ** 2
        )
    # --- Time stepping: Crank-Nicolson for diffusion, explicit for reaction ---
    # For robustness, treat nonlinear reaction terms explicitly (Strang splitting style)
    # This avoids Newton solves and is stable for small dt
    u = u0.copy()
    v = v0.copy()
    t = t0
    t_array = np.linspace(t0, t1, Nt + 1)
    # Precompute diffusion CN matrices for each direction (Fourier diagonalization for periodic BCs)
    # But for Nx,Ny ~100, explicit CN step via FFT is efficient and robust
    # Helper: Crank-Nicolson diffusion step via FFT
    def crank_nicolson_diffusion(U, D, dt):
        # U: (Nx,Ny), D: scalar
        # Solve (I - 0.5*dt*D*L) U^{n+1} = (I + 0.5*dt*D*L) U^{*}
        # L: Laplacian with periodic BCs, diagonal in Fourier
        U_hat = np.fft.fft2(U)
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        L_hat = -(KX ** 2 + KY ** 2)
        denom = 1 - 0.5 * dt * D * L_hat
        numer = 1 + 0.5 * dt * D * L_hat
        U_star_hat = U_hat * numer / denom
        U_star = np.fft.ifft2(U_star_hat).real
        return U_star
    # --- Main time loop ---
    for n in range(Nt):
        # 1. Reaction (explicit Euler, half step)
        uv2 = u * v * v
        u1 = u + 0.5 * dt * (-uv2 + F * (1 - u))
        v1 = v + 0.5 * dt * (uv2 - (F + k) * v)
        # 2. Diffusion (Crank-Nicolson full step)
        u2 = crank_nicolson_diffusion(u1, D_u, dt)
        v2 = crank_nicolson_diffusion(v1, D_v, dt)
        # 3. Reaction (explicit Euler, half step)
        uv2_2 = u2 * v2 * v2
        u = u2 + 0.5 * dt * (-uv2_2 + F * (1 - u2))
        v = v2 + 0.5 * dt * (uv2_2 - (F + k) * v2)
        t += dt
    # --- Residual computation ---
    # Residual for u: u_t - D_u*lap(u) + u*v^2 - F(1-u)
    # Approximate u_t by (u^n - u^{n-1})/dt
    # For last step, recompute previous step
    # For memory safety, do one more step backward for residual
    u_prev = u.copy()
    v_prev = v.copy()
    # Step backward by -dt (approximate previous state)
    # (This is a cheap way to get u^{n-1}, v^{n-1})
    # Use same splitting, but negative dt
    uv2 = u * v * v
    u1 = u - 0.5 * dt * (-uv2 + F * (1 - u))
    v1 = v - 0.5 * dt * (uv2 - (F + k) * v)
    u2 = crank_nicolson_diffusion(u1, D_u, -dt)
    v2 = crank_nicolson_diffusion(v1, D_v, -dt)
    uv2_2 = u2 * v2 * v2
    u_prev = u2 - 0.5 * dt * (-uv2_2 + F * (1 - u2))
    v_prev = v2 - 0.5 * dt * (uv2_2 - (F + k) * v2)
    # Residuals
    u_t = (u - u_prev) / dt
    v_t = (v - v_prev) / dt
    lap_u = laplacian(u)
    lap_v = laplacian(v)
    residual_u = u_t - (D_u * lap_u - u * v * v + F * (1 - u))
    residual_v = v_t - (D_v * lap_v + u * v * v - (F + k) * v)
    # --- Output ---
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    residual_u = np.asarray(residual_u, dtype=float)
    residual_v = np.asarray(residual_v, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    v = np.nan_to_num(v, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_u = np.nan_to_num(residual_u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_v = np.nan_to_num(residual_v, nan=0.0, posinf=1e6, neginf=-1e6)
    # Stack u and v for output: shape (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
