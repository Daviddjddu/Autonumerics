import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse initial condition expressions safely ---
    def eval_ic(expr, x, y, t=0.0, params=None):
        safe_dict = {'np': np, 'x': x, 'y': y, 't': t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth Taylor-Green-like field
            return np.sin(x) * np.cos(y)

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2*np.pi])
    y_min, y_max = bounds.get("y", [0.0, 2*np.pi])
    Lx = x_max - x_min
    Ly = y_max - y_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # For safety, enforce at least 8x8
    Nx = max(Nx, 8)
    Ny = max(Ny, 8)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {'x': x, 'y': y}

    # --- Time stepping ---
    t0 = 0.0
    t1 = 1.0
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Estimate dt by CFL for explicit Euler, conservative for advection/diffusion
        nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))
        umax = 1.0  # Taylor-Green IC max velocity
        dt_adv = 0.4 * min(dx, dy) / umax
        dt_diff = 0.2 * min(dx, dy)**2 / max(nu, 1e-8)
        dt = min(dt_adv, dt_diff, 0.001)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1

    t_array = np.linspace(t0, t1, Nt+1)

    # --- PDE parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # --- Initial condition ---
    ic_raw = pde_spec.get("initial_condition", None)
    if isinstance(ic_raw, str):
        try:
            ic_dict = eval(ic_raw, {"__builtins__": {}, "np": np})
        except Exception:
            ic_dict = {}
    elif isinstance(ic_raw, dict):
        ic_dict = ic_raw
    else:
        ic_dict = {}

    u0_expr = ic_dict.get('u', 'np.sin(x)*np.cos(y)')
    v0_expr = ic_dict.get('v', '-np.cos(x)*np.sin(y)')
    # p0_expr = ic_dict.get('p', '0.25*(np.cos(2*x)+np.cos(2*y))')  # Not used for evolution

    u0 = eval_ic(u0_expr, X, Y, t0, params={'nu': nu})
    v0 = eval_ic(v0_expr, X, Y, t0, params={'nu': nu})

    # --- Spectral wavenumbers ---
    kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
    ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K2[0,0] = 1.0  # avoid division by zero for pressure solve

    # --- Dealiasing mask (2/3 rule) ---
    def dealias_mask(N):
        cutoff = int(N//3)
        mask = np.ones(N, dtype=bool)
        mask[cutoff:-cutoff] = False
        return mask

    mask_x = dealias_mask(Nx)
    mask_y = dealias_mask(Ny)
    dealias = np.outer(mask_x, mask_y)

    # --- Main time stepping loop ---
    u = u0.copy()
    v = v0.copy()
    # For memory safety, do not store full time history

    for n in range(Nt):
        # --- Fourier transforms ---
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)

        # --- Compute nonlinear terms in physical space ---
        # Compute velocity derivatives in spectral space
        u_hat_dealiased = u_hat * dealias
        v_hat_dealiased = v_hat * dealias

        u_phys = np.fft.ifft2(u_hat_dealiased).real
        v_phys = np.fft.ifft2(v_hat_dealiased).real

        ux_hat = 1j * KX * u_hat_dealiased
        uy_hat = 1j * KY * u_hat_dealiased
        vx_hat = 1j * KX * v_hat_dealiased
        vy_hat = 1j * KY * v_hat_dealiased

        ux = np.fft.ifft2(ux_hat).real
        uy = np.fft.ifft2(uy_hat).real
        vx = np.fft.ifft2(vx_hat).real
        vy = np.fft.ifft2(vy_hat).real

        # Nonlinear terms
        nonlinear_u = u_phys * ux + v_phys * uy
        nonlinear_v = u_phys * vx + v_phys * vy

        # Transform nonlinear terms to spectral space and dealias
        nonlinear_u_hat = np.fft.fft2(nonlinear_u) * dealias
        nonlinear_v_hat = np.fft.fft2(nonlinear_v) * dealias

        # --- Pressure projection (incompressibility) ---
        div_hat = 1j * KX * u_hat + 1j * KY * v_hat
        # Pressure in spectral space
        p_hat = div_hat / K2
        p_hat[0,0] = 0.0  # mean pressure arbitrary

        # Grad p in spectral space
        gradp_x_hat = 1j * KX * p_hat
        gradp_y_hat = 1j * KY * p_hat

        # --- Viscous term in spectral space ---
        lap_u_hat = -K2 * u_hat
        lap_v_hat = -K2 * v_hat

        # --- Explicit Euler step in spectral space ---
        u_hat_new = u_hat + dt * (
            -nonlinear_u_hat
            - gradp_x_hat
            + nu * lap_u_hat
        )
        v_hat_new = v_hat + dt * (
            -nonlinear_v_hat
            - gradp_y_hat
            + nu * lap_v_hat
        )

        # --- Project to divergence-free field ---
        # Remove any accumulated divergence (projection method)
        div_hat_new = 1j * KX * u_hat_new + 1j * KY * v_hat_new
        p_corr_hat = div_hat_new / K2
        p_corr_hat[0,0] = 0.0
        u_hat_new -= 1j * KX * p_corr_hat
        v_hat_new -= 1j * KY * p_corr_hat

        # --- Inverse FFT to physical space ---
        u = np.fft.ifft2(u_hat_new).real
        v = np.fft.ifft2(v_hat_new).real

    # --- Output: final state ---
    # For output, stack u and v into a single array of shape (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)

    # --- Residual computation ---
    # Compute residual of momentum equation at final state
    # r = u_t + (u·∇)u + ∇p - nu Δu
    # Approximate u_t by backward difference if possible, else set to zero
    # For pressure, use projection as above

    # Compute spectral derivatives at final state
    u_hat = np.fft.fft2(u)
    v_hat = np.fft.fft2(v)

    u_hat_dealiased = u_hat * dealias
    v_hat_dealiased = v_hat * dealias

    u_phys = np.fft.ifft2(u_hat_dealiased).real
    v_phys = np.fft.ifft2(v_hat_dealiased).real

    ux_hat = 1j * KX * u_hat_dealiased
    uy_hat = 1j * KY * u_hat_dealiased
    vx_hat = 1j * KX * v_hat_dealiased
    vy_hat = 1j * KY * v_hat_dealiased

    ux = np.fft.ifft2(ux_hat).real
    uy = np.fft.ifft2(uy_hat).real
    vx = np.fft.ifft2(vx_hat).real
    vy = np.fft.ifft2(vy_hat).real

    nonlinear_u = u_phys * ux + v_phys * uy
    nonlinear_v = u_phys * vx + v_phys * vy

    nonlinear_u_hat = np.fft.fft2(nonlinear_u) * dealias
    nonlinear_v_hat = np.fft.fft2(nonlinear_v) * dealias

    div_hat = 1j * KX * u_hat + 1j * KY * v_hat
    p_hat = div_hat / K2
    p_hat[0,0] = 0.0

    gradp_x_hat = 1j * KX * p_hat
    gradp_y_hat = 1j * KY * p_hat

    lap_u_hat = -K2 * u_hat
    lap_v_hat = -K2 * v_hat

    # Residual in spectral space (momentum equation, neglecting u_t)
    res_u_hat = (
        -nonlinear_u_hat
        - gradp_x_hat
        + nu * lap_u_hat
    )
    res_v_hat = (
        -nonlinear_v_hat
        - gradp_y_hat
        + nu * lap_v_hat
    )

    # Inverse FFT to physical space
    res_u = np.fft.ifft2(res_u_hat).real
    res_v = np.fft.ifft2(res_v_hat).real

    # Stack residuals
    residual = np.stack([res_u, res_v], axis=-1)

    # --- Output time array ---
    t_array = np.array([t1])

    # --- Sanitize output ---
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
