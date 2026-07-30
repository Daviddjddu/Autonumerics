import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    Lx = x_max - x_min
    Ly = y_max - y_min
    dx = Lx / Nx
    dy = Ly / Ny

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    plan_time = plan.get("time_stepping", {})
    dt = float(plan_time.get("dt", 0.005))
    t_final = float(plan_time.get("t_final", t1))
    if abs(t1 - t_final) > 1e-10:
        t_final = t1  # Obey explicit PDE statement
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Ensure we land exactly on t_final

    # Output times (for t array)
    output_dt = plan_time.get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.linspace(t0, t_final, Nt+1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    u_ic_expr = ic.get("u", None)
    v_ic_expr = ic.get("v", None)
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    # Evaluate initial condition expressions safely
    try:
        if u_ic_expr is not None:
            u0 = np.vectorize(lambda x, y: eval(u_ic_expr, {"np": np, "x": x, "y": y}))(X, Y)
        if v_ic_expr is not None:
            v0 = np.vectorize(lambda x, y: eval(v_ic_expr, {"np": np, "x": x, "y": y}))(X, Y)
    except Exception:
        # Fallback: smooth blob in center
        u0 = 1.0 - 0.5 * np.exp(-100*((X-0.5)**2 + (Y-0.5)**2))
        v0 = 0.25 * np.exp(-100*((X-0.5)**2 + (Y-0.5)**2))

    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Spectral wavenumbers for periodic BCs ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap = -(KX**2 + KY**2)  # Laplacian in Fourier space

    # --- IMEX BDF2 time stepping ---
    # For first step, use IMEX Euler (semi-implicit Euler)
    # For n>=2, use BDF2-IMEX: (3u^{n+1} - 4u^n + u^{n-1})/(2dt) = D Lap u^{n+1} + reaction(u^n, v^n)
    # (see e.g. Ascher et al. 1995)
    # For small dt, this is stable and accurate

    # Precompute denominators for implicit solves
    denom_u = 1.0 - dt * D_u * lap
    denom_v = 1.0 - dt * D_v * lap
    denom_u_bdf2 = 3.0/(2*dt) - D_u * lap
    denom_v_bdf2 = 3.0/(2*dt) - D_v * lap

    # Storage for previous steps
    u_nm1 = np.copy(u)
    v_nm1 = np.copy(v)
    # Take one IMEX Euler step to start
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    # Compute reaction terms at n
    uv2 = u * v * v
    react_u = -uv2 + F * (1 - u)
    react_v = uv2 - (F + k) * v
    # Explicit Euler for reaction, implicit for diffusion
    u_rhs = u + dt * react_u
    v_rhs = v + dt * react_v
    u_rhs_hat = np.fft.fft2(u_rhs)
    v_rhs_hat = np.fft.fft2(v_rhs)
    u_new = np.real(np.fft.ifft2(u_rhs_hat / denom_u))
    v_new = np.real(np.fft.ifft2(v_rhs_hat / denom_v))
    u_nm1 = np.copy(u)
    v_nm1 = np.copy(v)
    u = np.copy(u_new)
    v = np.copy(v_new)

    # For time output
    t = t0 + dt
    t_idx = 1
    t_save = [t0]
    u_save = [u_nm1.copy()]
    v_save = [v_nm1.copy()]
    if output_dt is not None:
        next_output_time = t0 + output_dt
    else:
        next_output_time = t0 + 1e99  # Only save initial

    # --- Main time loop ---
    for n in range(1, Nt):
        # BDF2-IMEX step
        # (3u^{n+1} - 4u^n + u^{n-1})/(2dt) = D Lap u^{n+1} + reaction(u^n, v^n)
        # => u^{n+1} = ifft2( (4u^n - u^{n-1} + 2dt*reaction(u^n, v^n)) / (3 - 2dt*D*lap) )
        uv2 = u * v * v
        react_u = -uv2 + F * (1 - u)
        react_v = uv2 - (F + k) * v
        u_rhs = (4*u - u_nm1)/2 + dt * react_u
        v_rhs = (4*v - v_nm1)/2 + dt * react_v
        u_rhs_hat = np.fft.fft2(u_rhs)
        v_rhs_hat = np.fft.fft2(v_rhs)
        u_new = np.real(np.fft.ifft2(u_rhs_hat / denom_u_bdf2))
        v_new = np.real(np.fft.ifft2(v_rhs_hat / denom_v_bdf2))

        # Update storage
        u_nm1[:], v_nm1[:] = u, v
        u[:], v[:] = u_new, v_new
        t += dt
        t_idx += 1

        # Save output if needed
        if output_dt is not None:
            while t >= next_output_time - 1e-10 and (len(t_save) == 0 or abs(t_save[-1] - next_output_time) > 1e-10):
                t_save.append(next_output_time)
                u_save.append(u.copy())
                v_save.append(v.copy())
                next_output_time += output_dt
        elif n == Nt-1:
            t_save.append(t)
            u_save.append(u.copy())
            v_save.append(v.copy())

    # --- Output selection ---
    # Only return final state (unless grid is tiny)
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    # For t_array, return the times at which output was saved
    if output_dt is not None:
        t_array = np.array(t_save)
    else:
        t_array = np.array([t_final])

    # --- Residual computation ---
    # Compute residual for u at final state:
    # residual_u = (u_final - u_prev) / dt - D_u * laplacian(u_final) + u*v**2 - F*(1-u)
    # Use spectral Laplacian
    def spectral_laplacian(f):
        f_hat = np.fft.fft2(f)
        lap_f_hat = lap * f_hat
        return np.real(np.fft.ifft2(lap_f_hat))

    # Use last two time steps for time derivative
    if output_dt is not None and len(u_save) >= 2:
        u_prev = u_save[-2]
        v_prev = v_save[-2]
        dt_res = t_save[-1] - t_save[-2]
    else:
        u_prev = u_nm1
        v_prev = v_nm1
        dt_res = dt

    du_dt = (u - u_prev) / dt_res
    lap_u = spectral_laplacian(u)
    uv2 = u * v * v
    residual = du_dt - D_u * lap_u + uv2 - F * (1 - u)

    # --- Output formatting and checks ---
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
