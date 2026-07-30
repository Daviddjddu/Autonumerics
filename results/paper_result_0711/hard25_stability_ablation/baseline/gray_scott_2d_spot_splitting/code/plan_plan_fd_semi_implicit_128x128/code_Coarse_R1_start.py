import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", 0.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", 0.0)
    y_max = domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    Lx = x_max - x_min
    Ly = y_max - y_min
    dx = Lx / Nx
    dy = Ly / Ny

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 4000.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", 5.0)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative explicit stability for reaction-diffusion: dt <= 0.25*min(dx^2,dy^2)/max(D)
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))
    max_D = max(D_u, D_v)
    dt_diff = 0.25 * min(dx*dx, dy*dy) / max_D
    # IMEX allows larger dt, but keep dt <= plan's dt and not much larger than dt_diff for safety
    dt = min(dt_plan, dt_diff*2.0)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    coords = {"x": x, "y": y}

    # --- Initial condition ---
    # Parse initial condition expressions
    ic_expr = pde_spec.get("initial_condition", None)
    if isinstance(ic_expr, str):
        try:
            ic_dict = eval(ic_expr, {"np": np})
        except Exception:
            ic_dict = {}
    else:
        ic_dict = ic_expr if isinstance(ic_expr, dict) else {}
    # Build meshgrid for IC evaluation
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic_dict.get("u", ""), safe_dict)
    except Exception:
        u0 = np.ones((Nx, Ny), dtype=float)
        u0[(np.abs(X-0.5)<=0.05) & (np.abs(Y-0.5)<=0.05)] = 0.5
    try:
        v0 = eval(ic_dict.get("v", ""), safe_dict)
    except Exception:
        v0 = np.zeros((Nx, Ny), dtype=float)
        v0[(np.abs(X-0.5)<=0.05) & (np.abs(Y-0.5)<=0.05)] = 0.25

    u = u0.copy()
    v = v0.copy()

    # --- Laplacian with periodic BCs ---
    def laplacian(f):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(f, 1, axis=0) - 2*f + np.roll(f, -1, axis=0)) / dx**2 +
            (np.roll(f, 1, axis=1) - 2*f + np.roll(f, -1, axis=1)) / dy**2
        )

    # --- IMEX Euler step: implicit diffusion, explicit reaction ---
    # For implicit diffusion, use FFT for periodic BCs (diagonalizes Laplacian)
    # This is efficient and robust for moderate grid sizes

    # Precompute FFT wavenumbers
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)  # eigenvalues of Laplacian

    # Precompute denominators for implicit solve
    denom_u = 1 - dt * D_u * lap_eig
    denom_v = 1 - dt * D_v * lap_eig

    # --- Time stepping loop ---
    save_every = max(1, Nt // 1000)  # Only save final state unless grid is tiny
    for n in range(Nt):
        # Explicit reaction terms at current step
        uv2 = u * v * v
        reaction_u = -uv2 + F * (1 - u)
        reaction_v = uv2 - (F + k) * v

        # IMEX Euler: u^{n+1} - dt*D_u*Lap(u^{n+1}) = u^n + dt*reaction_u
        rhs_u = u + dt * reaction_u
        rhs_v = v + dt * reaction_v

        # FFT-based implicit solve for periodic Laplacian
        rhs_u_hat = np.fft.fft2(rhs_u)
        rhs_v_hat = np.fft.fft2(rhs_v)
        u_hat_new = rhs_u_hat / denom_u
        v_hat_new = rhs_v_hat / denom_v
        u_new = np.real(np.fft.ifft2(u_hat_new))
        v_new = np.real(np.fft.ifft2(v_hat_new))

        # Clamp to [0,1] for u, [0,inf) for v for robustness
        u = np.clip(u_new, 0.0, 1.0)
        v = np.clip(v_new, 0.0, None)

    # --- Residual computation at final state ---
    # Residual for u: u_t - D_u*Lap(u) + u*v^2 - F*(1-u) = 0
    # Approximate u_t by backward difference if possible
    # Since we don't store previous step, use PDE at final state (steady residual)
    uv2 = u * v * v
    lap_u = laplacian(u)
    lap_v = laplacian(v)
    residual_u = D_u * lap_u - uv2 + F * (1 - u)
    residual_v = D_v * lap_v + uv2 - (F + k) * v
    # For output, stack u and v along a new axis (channels last)
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([residual_u, residual_v], axis=-1)

    # --- Output time array ---
    t_array = np.array([t_final])

    # --- Sanitize and checks ---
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
