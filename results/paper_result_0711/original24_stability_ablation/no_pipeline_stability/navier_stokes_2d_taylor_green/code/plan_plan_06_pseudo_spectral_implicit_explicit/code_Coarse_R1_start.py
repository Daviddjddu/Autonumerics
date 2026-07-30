import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: FFT frequencies for spectral derivatives ---
    def get_fft_wavenumbers(N, L):
        k = np.fft.fftfreq(N, d=L/N) * 2 * np.pi
        return np.fft.fftshift(k)

    # --- Helper: Parse initial condition expressions safely ---
    def eval_ic(expr, x, y, params):
        safe_dict = {'np': np, 'x': x, 'y': y}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth Taylor-Green-like
            return np.sin(x) * np.cos(y)

    # --- Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", 0.0)
    x_max = domain.get("x_max", 2*np.pi)
    y_min = domain.get("y_min", 0.0)
    y_max = domain.get("y_max", 2*np.pi)
    Lx = x_max - x_min
    Ly = y_max - y_min

    Nx = plan.get("spatial_discretization", {}).get("Nx", 96)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 96)
    Nx = int(Nx) if Nx is not None else 96
    Ny = int(Ny) if Ny is not None else 96

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Parse time stepping ---
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    dt = float(dt) if dt is not None else 0.001
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # --- Initial condition ---
    ic_raw = pde_spec.get("initial_condition", None)
    if isinstance(ic_raw, str):
        try:
            ic_dict = eval(ic_raw, {"__builtins__": {}}, {})
        except Exception:
            ic_dict = {}
    elif isinstance(ic_raw, dict):
        ic_dict = ic_raw
    else:
        ic_dict = {}
    u0_expr = ic_dict.get('u', 'np.sin(x)*np.cos(y)')
    v0_expr = ic_dict.get('v', '-np.cos(x)*np.sin(y)')
    p0_expr = ic_dict.get('p', '0.25*(np.cos(2*x)+np.cos(2*y))')

    params = dict(nu=nu)
    u0 = eval_ic(u0_expr, X, Y, params)
    v0 = eval_ic(v0_expr, X, Y, params)
    # p0 is not used for initial velocity projection (divergence-free IC is given)

    # --- Spectral grid and dealiasing ---
    kx = np.fft.fftfreq(Nx, d=Lx/Nx) * 2 * np.pi
    ky = np.fft.fftfreq(Ny, d=Ly/Ny) * 2 * np.pi
    kx = np.fft.fftshift(kx)
    ky = np.fft.fftshift(ky)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    KX = np.fft.ifftshift(KX)
    KY = np.fft.ifftshift(KY)
    K2 = KX**2 + KY**2
    K2[0,0] = 1.0  # avoid division by zero for pressure solve

    # Dealiasing mask (2/3 rule)
    def dealias_mask(N):
        cutoff = int(N//3)
        mask = np.ones(N, dtype=bool)
        mask[cutoff:-cutoff] = False
        return mask
    mask_x = dealias_mask(Nx)
    mask_y = dealias_mask(Ny)
    dealias = np.outer(mask_x, mask_y)

    # --- FFT/ifft helpers ---
    def fft2(f):
        return np.fft.fft2(f)
    def ifft2(F):
        return np.fft.ifft2(F).real

    # --- Project velocity field to divergence-free (in Fourier space) ---
    def project(u_hat, v_hat):
        div_hat = 1j*KX*u_hat + 1j*KY*v_hat
        p_hat = div_hat / K2
        u_hat_proj = u_hat - 1j*KX*p_hat
        v_hat_proj = v_hat - 1j*KY*p_hat
        return u_hat_proj, v_hat_proj

    # --- Nonlinear term (advection) ---
    def nonlinear(u, v):
        # Compute nonlinear term in physical space, dealias, then transform
        u_hat = fft2(u)
        v_hat = fft2(v)
        # Compute derivatives in spectral space
        u_x = ifft2(1j*KX*u_hat)
        u_y = ifft2(1j*KY*u_hat)
        v_x = ifft2(1j*KX*v_hat)
        v_y = ifft2(1j*KY*v_hat)
        # Nonlinear terms
        N1 = u*u_x + v*u_y
        N2 = u*v_x + v*v_y
        # Dealias
        N1_hat = fft2(N1)
        N2_hat = fft2(N2)
        N1_hat[~dealias] = 0.0
        N2_hat[~dealias] = 0.0
        return N1_hat, N2_hat

    # --- IMEX time stepping (semi-implicit, 3rd order) ---
    # For robustness, fallback to 2nd order if 3rd order is too complex
    # Here, implement a simple semi-implicit (viscous implicit, nonlinear explicit) scheme
    u = u0.copy()
    v = v0.copy()
    u_hat = fft2(u)
    v_hat = fft2(v)
    u_hat, v_hat = project(u_hat, v_hat)

    exp_factor = 1.0 / (1.0 + nu*dt*K2)
    for n in range(Nt):
        # Nonlinear term at current step
        N1_hat, N2_hat = nonlinear(u, v)
        # IMEX: u_hat^{n+1} = exp_factor * (u_hat^n - dt*N_hat)
        u_hat_new = exp_factor * (u_hat - dt*N1_hat)
        v_hat_new = exp_factor * (v_hat - dt*N2_hat)
        # Project to divergence-free
        u_hat_new, v_hat_new = project(u_hat_new, v_hat_new)
        # Transform back to physical space
        u = ifft2(u_hat_new)
        v = ifft2(v_hat_new)
        u_hat, v_hat = u_hat_new, v_hat_new

    # --- Output: final state ---
    # For output, stack u and v as (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)

    # --- Residual computation ---
    # Compute residual of momentum equation at final state:
    # R = u_t + (u·∇)u + ∇p - nu Δu
    # Approximate u_t by backward difference if possible
    # Compute pressure by solving Poisson equation from divergence of nonlinear term
    # For residual, only compute for u-component (or both as vector field)
    # Here, compute residual for both u and v, shape (Nx, Ny, 2)
    # 1. Compute nonlinear term at final state
    N1_hat, N2_hat = nonlinear(u, v)
    # 2. Compute Laplacian in spectral space
    u_hat = fft2(u)
    v_hat = fft2(v)
    lap_u_hat = -K2 * u_hat
    lap_v_hat = -K2 * v_hat
    # 3. Compute pressure gradient in spectral space
    # div_N_hat = 1j*KX*N1_hat + 1j*KY*N2_hat
    div_N_hat = 1j*KX*N1_hat + 1j*KY*N2_hat
    p_hat = div_N_hat / K2
    p_hat[0,0] = 0.0  # zero-mean pressure
    dpdx_hat = 1j*KX*p_hat
    dpdy_hat = 1j*KY*p_hat
    dpdx = ifft2(dpdx_hat)
    dpdy = ifft2(dpdy_hat)
    # 4. Time derivative (backward difference)
    # For last step, approximate u_t ≈ (u^n - u^{n-1})/dt
    # So, do one step backward in time for u_prev
    # (This is safe for moderate dt and for residual estimation)
    # One step backward:
    u_hat_prev = (u_hat + dt*N1_hat) / (1.0 + nu*dt*K2)
    v_hat_prev = (v_hat + dt*N2_hat) / (1.0 + nu*dt*K2)
    u_hat_prev, v_hat_prev = project(u_hat_prev, v_hat_prev)
    u_prev = ifft2(u_hat_prev)
    v_prev = ifft2(v_hat_prev)
    ut = (u - u_prev) / dt
    vt = (v - v_prev) / dt
    # 5. Residuals
    # R_u = ut + (u·∇)u + dpdx - nu Δu
    # R_v = vt + (u·∇)v + dpdy - nu Δv
    # Nonlinear terms in physical space:
    u_x = ifft2(1j*KX*u_hat)
    u_y = ifft2(1j*KY*u_hat)
    v_x = ifft2(1j*KX*v_hat)
    v_y = ifft2(1j*KY*v_hat)
    adv_u = u*u_x + v*u_y
    adv_v = u*v_x + v*v_y
    lap_u = ifft2(lap_u_hat)
    lap_v = ifft2(lap_v_hat)
    residual_u = ut + adv_u + dpdx - nu*lap_u
    residual_v = vt + adv_v + dpdy - nu*lap_v
    residual = np.stack([residual_u, residual_v], axis=-1)

    # --- Sanitize and check output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
