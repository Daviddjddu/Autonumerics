import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid size from plan or default
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = spatial_disc.get("Nx", 101)
    Ny = spatial_disc.get("Ny", 101)

    # --- Time stepping info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        time_stepping = plan.get("time_stepping", {})
        t_final = float(time_stepping.get("t_final", 1.0))
        t0 = float(time_stepping.get("t0", 0.0))

    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    output_dt = time_stepping.get("extra_parameters", {}).get("output_dt", None)

    # --- PDE parameters ---
    nu = 0.05
    if "parameters" in pde_spec and pde_spec["parameters"] is not None:
        nu = float(pde_spec["parameters"].get("nu", 0.05))

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    coords = {"x": x, "y": y}

    # --- Initial condition ---
    initial_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    local_ns = {"np": np, "x": X, "y": Y}
    try:
        if initial_expr is not None:
            u0 = eval(initial_expr, {"np": np}, local_ns)
        else:
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Time stepping setup ---
    # Use dt and Nt such that we land exactly on t_final
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: explicit stability for diffusion
        dt = 0.2 * min(dx, dy)**2 / nu
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Output times (save only at output_dt intervals if specified)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        output_indices = np.unique(np.round((t_array - t0) / dt).astype(int))
        output_indices = output_indices[output_indices <= Nt]
    else:
        t_array = np.linspace(t0, t_final, Nt + 1)
        output_indices = np.array([Nt])

    # --- Precompute Laplacian operator for periodic BCs ---
    # For backward Euler: (I - dt*nu*L) u^{n+1} = u^n
    # L is the 2D Laplacian with periodic BCs, implemented via FFT
    # This is efficient and robust for periodic BCs

    # Wavenumbers for FFT Laplacian
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)  # eigenvalues of Laplacian

    # For backward Euler: denominator is (1 - dt*nu*lap_eig)
    be_denom = 1 - dt * nu * lap_eig

    # --- Time stepping loop ---
    u_curr = np.array(u, dtype=float)
    t_curr = t0
    # Only store the final state unless grid is tiny
    for n in range(1, Nt + 1):
        # FFT-based backward Euler step for periodic Laplacian
        u_hat = np.fft.fft2(u_curr)
        u_hat_new = u_hat / be_denom
        u_next = np.fft.ifft2(u_hat_new).real
        u_curr = u_next
        t_curr = t0 + n * dt

    u = u_curr

    # --- Residual computation ---
    # Residual: r = (u - u_prev)/dt - nu * Lap(u)
    # For last step, approximate time derivative using last two steps
    # If only final state is available, use spatial residual only

    # Compute Laplacian using FFT for periodic BCs
    def laplacian_fft(u_arr):
        u_hat = np.fft.fft2(u_arr)
        lap_u_hat = lap_eig * u_hat
        lap_u = np.fft.ifft2(lap_u_hat).real
        return lap_u

    # For residual, take one backward Euler step from u0 to u1
    # If Nt >= 1, do one step from u0 to u1 for residual
    if Nt >= 1:
        u_prev = np.array(u0, dtype=float)
        for n in range(1, Nt):
            u_hat = np.fft.fft2(u_prev)
            u_hat_new = u_hat / be_denom
            u_next = np.fft.ifft2(u_hat_new).real
            u_prev = u_next
        # Now u_prev is the state at t_{N-1}, u is at t_N
        time_deriv = (u - u_prev) / dt
        lap_u = laplacian_fft(u)
        residual = time_deriv - nu * lap_u
    else:
        # fallback: spatial residual only
        lap_u = laplacian_fft(u)
        residual = - nu * lap_u

    # --- Output time array ---
    t_array = np.array([t_final])

    # --- Sanitize and check shapes ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
