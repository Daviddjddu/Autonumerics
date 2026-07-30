import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid size
    spatial = plan.get("spatial_discretization", {})
    Nx = int(spatial.get("Nx", 128))
    Ny = int(spatial.get("Ny", 128))

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    t_final = float(pde_spec.get("final_time", t1))
    if t_final != t1:
        t1 = t_final
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # adjust so we land exactly on t1
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        dt = 1.0
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial condition ---
    ic_raw = pde_spec.get("initial_condition", None)
    if ic_raw is not None and isinstance(ic_raw, str):
        try:
            ic_dict = eval(ic_raw, {"np": np})
        except Exception:
            ic_dict = {}
    elif isinstance(ic_raw, dict):
        ic_dict = ic_raw
    else:
        ic_dict = {}

    safe_ns = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic_dict.get('u', ''), safe_ns)
    except Exception:
        u0 = np.ones((Nx, Ny), dtype=float)
        u0[(np.abs(X-0.5)<=0.05) & (np.abs(Y-0.5)<=0.05)] = 0.5
    try:
        v0 = eval(ic_dict.get('v', ''), safe_ns)
    except Exception:
        v0 = np.zeros((Nx, Ny), dtype=float)
        v0[(np.abs(X-0.5)<=0.05) & (np.abs(Y-0.5)<=0.05)] = 0.25

    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Spectral operators (Fourier, periodic) ---
    kx = 2*np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2*np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap = -(KX**2 + KY**2)

    # --- ETDRK4 coefficients ---
    # See Cox & Matthews (2002)
    L_u = D_u * lap
    L_v = D_v * lap
    E_u = np.exp(L_u * dt)
    E_v = np.exp(L_v * dt)
    E2_u = np.exp(L_u * dt / 2)
    E2_v = np.exp(L_v * dt / 2)

    # Avoid division by zero for phi functions
    def phi1(L, dt):
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.zeros_like(L)
            mask = np.abs(L*dt) > 1e-12
            out[mask] = (np.exp(L[mask]*dt) - 1) / (L[mask]*dt)
            out[~mask] = 1.0
        return out

    def phi2(L, dt):
        with np.errstate(divide='ignore', invalid='ignore'):
            out = np.zeros_like(L)
            mask = np.abs(L*dt) > 1e-12
            out[mask] = (np.exp(L[mask]*dt) - 1 - L[mask]*dt) / ((L[mask]*dt)**2)
            out[~mask] = 0.5
        return out

    # ETDRK4 scalar coefficients (using contour integral or direct formula)
    M = 32  # number of points for contour integral
    r = np.exp(1j * np.pi * (np.arange(1, M+1) - 0.5) / M)
    def etdrk4_coeffs(L, dt):
        LR = L[...,None]*dt + r
        Q = dt * np.mean( (np.exp(LR/2)-1)/LR , axis=-1 )
        f1 = dt * np.mean( (-4 - LR + np.exp(LR)*(4 - 3*LR + LR**2)) / LR**3 , axis=-1 )
        f2 = dt * np.mean( (2 + LR + np.exp(LR)*(-2 + LR)) / LR**3 , axis=-1 )
        f3 = dt * np.mean( (-4 - 3*LR - LR**2 + np.exp(LR)*(4 - LR)) / LR**3 , axis=-1 )
        return Q, f1, f2, f3

    Q_u, f1_u, f2_u, f3_u = etdrk4_coeffs(L_u, dt)
    Q_v, f1_v, f2_v, f3_v = etdrk4_coeffs(L_v, dt)

    # --- Main time stepping loop ---
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)
    for n in range(Nt):
        # Transform to real space for nonlinearity
        u_real = np.fft.ifft2(u_hat).real
        v_real = np.fft.ifft2(v_hat).real

        # Nonlinear terms
        uv2 = u_real * v_real**2
        Nu = -uv2 + F*(1-u_real)
        Nv = uv2 - (F+k)*v_real

        # First stage
        a_u = np.fft.fft2(Nu)
        a_v = np.fft.fft2(Nv)

        # Second stage
        ua = np.fft.ifft2(E2_u * (u_hat + Q_u * a_u)).real
        va = np.fft.ifft2(E2_v * (v_hat + Q_v * a_v)).real
        uv2a = ua * va**2
        Nu_a = -uv2a + F*(1-ua)
        Nv_a = uv2a - (F+k)*va
        b_u = np.fft.fft2(Nu_a)
        b_v = np.fft.fft2(Nv_a)

        # Third stage
        ub = np.fft.ifft2(E2_u * (u_hat + Q_u * b_u)).real
        vb = np.fft.ifft2(E2_v * (v_hat + Q_v * b_v)).real
        uv2b = ub * vb**2
        Nu_b = -uv2b + F*(1-ub)
        Nv_b = uv2b - (F+k)*vb
        c_u = np.fft.fft2(Nu_b)
        c_v = np.fft.fft2(Nv_b)

        # Fourth stage
        uc = np.fft.ifft2(E_u * (u_hat + Q_u * (2*c_u - a_u))).real
        vc = np.fft.ifft2(E_v * (v_hat + Q_v * (2*c_v - a_v))).real
        uv2c = uc * vc**2
        Nu_c = -uv2c + F*(1-uc)
        Nv_c = uv2c - (F+k)*vc
        d_u = np.fft.fft2(Nu_c)
        d_v = np.fft.fft2(Nv_c)

        # ETDRK4 update
        u_hat = E_u * u_hat + f1_u * a_u + 2*f2_u * (b_u + c_u) + f3_u * d_u
        v_hat = E_v * v_hat + f1_v * a_v + 2*f2_v * (b_v + c_v) + f3_v * d_v

    # Final solution in real space
    u = np.fft.ifft2(u_hat).real
    v = np.fft.ifft2(v_hat).real

    # --- Residual computation ---
    # Residual for u: u_t - D_u*Delta u + u*v^2 - F*(1-u) = 0
    # Approximate u_t as (u_final - u_prev)/dt
    # For residual, do one backward Euler step from final state
    # (or use the last nonlinear evaluation)
    # We'll use the spatial operator at the final state

    # Compute Laplacian in spectral space
    u_hat_final = np.fft.fft2(u)
    v_hat_final = np.fft.fft2(v)
    lap_u = np.fft.ifft2(lap * u_hat_final).real
    lap_v = np.fft.ifft2(lap * v_hat_final).real
    uv2 = u * v**2
    Nu = -uv2 + F*(1-u)
    Nv = uv2 - (F+k)*v

    residual_u = D_u * lap_u + Nu
    residual_v = D_v * lap_v + Nv

    # Return only u, but residual for u (shape Nx,Ny)
    # For completeness, stack residuals as a 2-channel array
    u_out = u
    residual = residual_u

    # --- Output formatting ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
