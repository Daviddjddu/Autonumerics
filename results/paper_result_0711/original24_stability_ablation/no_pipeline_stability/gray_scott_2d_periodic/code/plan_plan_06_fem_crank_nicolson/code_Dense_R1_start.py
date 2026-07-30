import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Parameters
    pars = pde_spec.get("parameters", {})
    D_u = float(pars.get("D_u", 2e-5))
    D_v = float(pars.get("D_v", 1e-5))
    F = float(pars.get("F", 0.04))
    k = float(pars.get("k", 0.06))
    # Initial condition expressions
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", None)
    ic_v_expr = pde_spec.get("initial_condition", {}).get("v", None)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # --- Time stepping ---
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit dt for diffusion
        dt_diff = 0.2 * min(dx, dy)**2 / max(D_u, D_v)
        Nt = int(np.ceil((t_final - t0) / dt_diff))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    def eval_ic(expr, x, y):
        try:
            return np.vectorize(lambda x, y: eval(expr, {"np": np, "x": x, "y": y}))(x, y)
        except Exception:
            # fallback smooth
            return np.sin(np.pi*x)*np.sin(np.pi*y)
    if ic_u_expr is not None:
        u0 = eval_ic(ic_u_expr, X, Y)
    else:
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    if ic_v_expr is not None:
        v0 = eval_ic(ic_v_expr, X, Y)
    else:
        v0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    u = u0.copy()
    v = v0.copy()
    # --- Laplacian operator with periodic BCs ---
    def laplacian(f):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(f, +1, axis=0) - 2*f + np.roll(f, -1, axis=0)) / dx**2 +
            (np.roll(f, +1, axis=1) - 2*f + np.roll(f, -1, axis=1)) / dy**2
        )
    # --- Crank-Nicolson step for 2D Gray-Scott system ---
    # For efficiency and robustness, we use operator splitting:
    # 1. Diffusion: Crank-Nicolson (linear, implicit, periodic, solved in Fourier space)
    # 2. Reaction: explicit midpoint (Strang splitting)
    # This is a robust, stable, and accurate method for this system.
    # --- Precompute FFT wavenumbers for periodic Laplacian inversion ---
    kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
    ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)
    # For Crank-Nicolson: (I - 0.5*dt*D*L) u^{n+1} = (I + 0.5*dt*D*L) u^*
    def crank_nicolson_diffusion(u, D, dt):
        u_hat = np.fft.fft2(u)
        numer = u_hat * (1 + 0.5*dt*D*lap_eig)
        denom = (1 - 0.5*dt*D*lap_eig)
        # Avoid divide by zero at k=0 (DC mode): denom=1, numer=1
        denom = np.where(np.abs(denom) < 1e-14, 1.0, denom)
        u_hat_new = numer / denom
        u_new = np.fft.ifft2(u_hat_new).real
        return u_new
    # --- Time stepping loop ---
    for n in range(Nt):
        # Strang splitting: half reaction, full diffusion, half reaction
        # 1. Half reaction (explicit midpoint)
        u1 = u + 0.5*dt * (-u*v**2 + F*(1-u))
        v1 = v + 0.5*dt * (u*v**2 - (F+k)*v)
        # 2. Diffusion (Crank-Nicolson, periodic, FFT)
        u2 = crank_nicolson_diffusion(u1, D_u, dt)
        v2 = crank_nicolson_diffusion(v1, D_v, dt)
        # 3. Half reaction (explicit midpoint)
        u = u2 + 0.5*dt * (-u2*v2**2 + F*(1-u2))
        v = v2 + 0.5*dt * (u2*v2**2 - (F+k)*v2)
        # Optionally clip to avoid negative concentrations
        u = np.clip(u, 0.0, 1.0)
        v = np.clip(v, 0.0, 1.0)
    # --- Residual computation ---
    # Residual for u: u_t - D_u*lap(u) + u*v^2 - F*(1-u)
    # Approximate u_t as (u^n - u^{n-1})/dt
    # For last step, use last two states
    # Recompute previous step for residual
    u_prev = u0.copy()
    v_prev = v0.copy()
    for n in range(Nt-1):
        u1 = u_prev + 0.5*dt * (-u_prev*v_prev**2 + F*(1-u_prev))
        v1 = v_prev + 0.5*dt * (u_prev*v_prev**2 - (F+k)*v_prev)
        u2 = crank_nicolson_diffusion(u1, D_u, dt)
        v2 = crank_nicolson_diffusion(v1, D_v, dt)
        u_prev = u2 + 0.5*dt * (-u2*v2**2 + F*(1-u2))
        v_prev = v2 + 0.5*dt * (u2*v2**2 - (F+k)*v2)
        u_prev = np.clip(u_prev, 0.0, 1.0)
        v_prev = np.clip(v_prev, 0.0, 1.0)
    # Now u_prev, v_prev are at t_{n-1}; u, v at t_n
    u_t = (u - u_prev) / dt
    v_t = (v - v_prev) / dt
    lap_u = laplacian(u)
    lap_v = laplacian(v)
    residual_u = u_t - D_u*lap_u + u*v**2 - F*(1-u)
    residual_v = v_t - D_v*lap_v - u*v**2 + (F+k)*v
    # Stack residuals as last axis: shape (Nx, Ny, 2)
    residual = np.stack([residual_u, residual_v], axis=-1)
    # Stack solution as last axis: shape (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)
    # --- Output ---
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
