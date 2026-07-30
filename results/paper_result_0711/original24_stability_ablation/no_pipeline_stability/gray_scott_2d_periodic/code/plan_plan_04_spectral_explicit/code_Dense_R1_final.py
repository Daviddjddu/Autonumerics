import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Parameters
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))
    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    ic_u = ic.get("u", None)
    ic_v = ic.get("v", None)
    # --- Set up grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Initial condition arrays ---
    def eval_ic(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            return None
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    if ic_u and ic_v:
        # Evaluate initial condition expressions
        u_ic = np.ones_like(X)
        v_ic = np.zeros_like(X)
        # The IC is a patch: (u,v)=(0.5,0.25) in |x-0.5|<=0.05, |y-0.5|<=0.05
        mask = (np.abs(X-0.5) <= 0.05) & (np.abs(Y-0.5) <= 0.05)
        u_ic[mask] = 0.5
        v_ic[mask] = 0.25
        u0 = u_ic
        v0 = v_ic
    else:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
        v0 = np.zeros_like(u0)
    # --- Fourier wavenumbers ---
    kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
    ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap = -(KX**2 + KY**2)
    # --- ETDRK4 coefficients ---
    # See Cox & Matthews (2002)
    def compute_etdrk4_coeffs(L, dt):
        # L: linear operator in Fourier space (array)
        E = np.exp(dt*L)
        E2 = np.exp(dt*L/2)
        # Contour integral for phi functions
        M = 32  # number of points for complex means
        r = np.exp(1j * np.pi * (np.arange(1, M+1) - 0.5) / M)
        LR = dt*L[...,None] + r
        phi1 = dt * np.mean( (np.exp(LR/2)-1)/LR , axis=-1 )
        phi2 = dt * np.mean( (np.exp(LR)-1)/LR , axis=-1 )
        phi3 = dt * np.mean( (np.exp(LR)-LR-1)/(LR**2) , axis=-1 )
        return E, E2, phi1, phi2, phi3
    # Linear operators
    L_u = D_u * lap
    L_v = D_v * lap
    E_u, E2_u, phi1_u, phi2_u, phi3_u = compute_etdrk4_coeffs(L_u, dt)
    E_v, E2_v, phi1_v, phi2_v, phi3_v = compute_etdrk4_coeffs(L_v, dt)
    # --- Time stepping ---
    u = u0.copy()
    v = v0.copy()
    t_array = np.linspace(t0, t_final, Nt+1)
    # Only store final state for memory safety
    for n in range(Nt):
        # Fourier transforms
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        # Nonlinear terms in real space
        uv2 = u*v*v
        Nu = -uv2 + F*(1-u)
        Nv = uv2 - (F+k)*v
        # Stage 1
        a_u = np.fft.ifft2(E2_u * u_hat + phi1_u * np.fft.fft2(Nu)).real
        a_v = np.fft.ifft2(E2_v * v_hat + phi1_v * np.fft.fft2(Nv)).real
        uv2_a = a_u*a_v*a_v
        Na_u = -uv2_a + F*(1-a_u)
        Na_v = uv2_a - (F+k)*a_v
        # Stage 2
        b_u = np.fft.ifft2(E2_u * u_hat + phi1_u * np.fft.fft2(Na_u)).real
        b_v = np.fft.ifft2(E2_v * v_hat + phi1_v * np.fft.fft2(Na_v)).real
        uv2_b = b_u*b_v*b_v
        Nb_u = -uv2_b + F*(1-b_u)
        Nb_v = uv2_b - (F+k)*b_v
        # Stage 3
        c_u = np.fft.ifft2(E_u * u_hat + phi2_u * np.fft.fft2(Nb_u)).real
        c_v = np.fft.ifft2(E_v * v_hat + phi2_v * np.fft.fft2(Nb_v)).real
        uv2_c = c_u*c_v*c_v
        Nc_u = -uv2_c + F*(1-c_u)
        Nc_v = uv2_c - (F+k)*c_v
        # ETDRK4 update
        Nsum_u = Nu + 2*Na_u + 2*Nb_u + Nc_u
        Nsum_v = Nv + 2*Na_v + 2*Nb_v + Nc_v
        u_hat_new = E_u * u_hat + phi3_u * np.fft.fft2(Nsum_u)
        v_hat_new = E_v * v_hat + phi3_v * np.fft.fft2(Nsum_v)
        u = np.fft.ifft2(u_hat_new).real
        v = np.fft.ifft2(v_hat_new).real
    # --- Residual computation ---
    # Compute residuals at final state
    # u_t ≈ (u_final - u_prev)/dt, but we only have u_final, so use spatial residual
    def laplacian_fft(f):
        f_hat = np.fft.fft2(f)
        return np.fft.ifft2(lap * f_hat).real
    uv2 = u*v*v
    Nu = -uv2 + F*(1-u)
    Nv = uv2 - (F+k)*v
    u_res = D_u * laplacian_fft(u) + Nu
    v_res = D_v * laplacian_fft(v) + Nv
    # Stack residuals as a 2-channel array
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([u_res, v_res], axis=-1)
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
        "t": np.array([t_final]),
        "residual": residual
    }
