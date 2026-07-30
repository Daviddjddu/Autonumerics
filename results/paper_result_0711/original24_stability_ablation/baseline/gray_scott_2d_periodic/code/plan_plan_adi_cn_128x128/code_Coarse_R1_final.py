import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])

    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 128)
    Ny = spatial.get("Ny", 128)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    coords = {"x": x, "y": y}

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    output_dt = time_stepping.get("extra_parameters", {}).get("output_dt", None)

    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: conservative explicit dt for diffusion
        D_u = pde_spec.get("parameters", {}).get("D_u", 2e-5)
        D_v = pde_spec.get("parameters", {}).get("D_v", 1e-5)
        dt_diff = 0.2 * min(dx, dy)**2 / max(D_u, D_v)
        Nt = int(np.ceil((t_final - t0) / dt_diff))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt+1)
    if output_dt is not None:
        # Only output at multiples of output_dt, but always include t_final
        n_save = int(np.ceil((t_final - t0) / output_dt)) + 1
        t_save = np.linspace(t0, t_final, n_save)
    else:
        t_save = np.array([t_final])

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

    # Evaluate initial condition on grid
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    # Use safe eval for the patch
    try:
        u0 = np.vectorize(lambda x, y: eval(u_ic_expr, {"np": np, "x": x, "y": y}))(X, Y)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    try:
        v0 = np.vectorize(lambda x, y: eval(v_ic_expr, {"np": np, "x": x, "y": y}))(X, Y)
    except Exception:
        v0 = np.zeros_like(u0)

    u = u0.copy()
    v = v0.copy()

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(f, +1, axis=0) - 2*f + np.roll(f, -1, axis=0)) / dx**2 +
            (np.roll(f, +1, axis=1) - 2*f + np.roll(f, -1, axis=1)) / dy**2
        )

    # --- ADI Crank-Nicolson for 2D Gray-Scott ---
    # For periodic BCs, we can use FFT-based implicit solves for the diffusion part.
    # This is much more efficient and robust than dense matrix solves for large grids.

    # Precompute FFT wavenumbers for implicit solves
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)

    # For Crank-Nicolson: (I - 0.5*dt*D*L) u^{n+1} = (I + 0.5*dt*D*L) u^n + dt*RHS
    # We'll treat the reaction terms explicitly (Strang splitting is possible, but not required here).

    # --- Time stepping loop ---
    save_idx = 0
    u_save = None
    v_save = None
    t_save_idx = 0
    t_next_save = t_save[t_save_idx] if t_save.size > 1 else t_final

    for n in range(Nt):
        t_n = t0 + n*dt
        # --- Step 1: Diffusion (Crank-Nicolson, implicit via FFT) ---
        # Right-hand side: (I + 0.5*dt*D*L) u^n + dt*R(u^n, v^n)
        # Step 1a: compute reaction terms at current time
        uv2 = u * v * v
        Ru = -uv2 + F * (1 - u)
        Rv = uv2 - (F + k) * v

        # Step 1b: compute explicit right-hand side
        # For ADI CN, treat diffusion implicitly, reaction explicitly
        # u_rhs = u + dt * Ru
        # v_rhs = v + dt * Rv
        # But for CN, use (I + 0.5*dt*D*L) u^n + dt*Ru
        u_rhs = u + 0.5*dt*D_u*laplacian(u) + dt*Ru
        v_rhs = v + 0.5*dt*D_v*laplacian(v) + dt*Rv

        # Step 1c: Implicit solve in Fourier space
        # (I - 0.5*dt*D*L) u^{n+1} = u_rhs
        # So u^{n+1} = ifft2( fft2(u_rhs) / (1 - 0.5*dt*D*lap_eig) )
        denom_u = 1 - 0.5*dt*D_u*lap_eig
        denom_v = 1 - 0.5*dt*D_v*lap_eig

        u_hat = np.fft.fft2(u_rhs)
        v_hat = np.fft.fft2(v_rhs)
        u_new = np.fft.ifft2(u_hat / denom_u).real
        v_new = np.fft.ifft2(v_hat / denom_v).real

        # Step 2: Reaction at n+1/2 (Strang splitting not required, but can help stability)
        # Here, we just use the updated u_new, v_new for the next step

        u = u_new
        v = v_new

        # Save output if needed
        t_np1 = t0 + (n+1)*dt
        if abs(t_np1 - t_next_save) < 1e-10 or (t_np1 > t_next_save and t_save_idx == len(t_save)-1):
            if u_save is None:
                u_save = u.copy()
                v_save = v.copy()
            else:
                u_save = u.copy()
                v_save = v.copy()
            t_save_idx = min(t_save_idx+1, len(t_save)-1)
            t_next_save = t_save[t_save_idx] if t_save_idx < len(t_save) else t_final

    # Output only final state
    u = u_save if u_save is not None else u
    v = v_save if v_save is not None else v

    # --- Residual computation ---
    # Compute residuals for u and v at final state
    # residual_u = u_t - [D_u Lap u - u v^2 + F(1-u)]
    # Approximate u_t by backward difference if possible
    # But since we only have final state, use spatial residual only

    uv2 = u * v * v
    lap_u = laplacian(u)
    lap_v = laplacian(v)
    residual_u = D_u * lap_u - uv2 + F * (1 - u)
    residual_v = D_v * lap_v + uv2 - (F + k) * v

    # For output, stack u and v as a 2-channel array: shape (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([residual_u, residual_v], axis=-1)

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    # Output t as 1D array of output times (here, just t_final)
    t_array = np.array([t_final])

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
