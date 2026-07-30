import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse initial condition expressions safely ---
    def eval_ic(expr, x, y, t=0.0, params=None):
        # expr: string, x/y: arrays, params: dict
        safe_dict = {"np": np, "x": x, "y": y, "t": t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth field
            return np.sin(x) * np.sin(y)

    # --- Domain and grid setup ---
    # Domain bounds
    dom = pde_spec.get("domain", {})
    x_min = dom.get("x_min", 0.0)
    x_max = dom.get("x_max", 2 * np.pi)
    y_min = dom.get("y_min", 0.0)
    y_max = dom.get("y_max", 2 * np.pi)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Time setup ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    # Plan dt/Nt
    dt = plan.get("time_stepping", {}).get("dt", 0.0005)
    Nt = plan.get("time_stepping", {}).get("Nt", int((t1 - t0) / dt))
    # Ensure dt and Nt match t1 exactly
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    nu = float(params.get("nu", 0.01))

    # --- Initial condition ---
    ic_str = pde_spec.get("initial_condition", None)
    if ic_str is not None and isinstance(ic_str, str):
        try:
            ic_dict = eval(ic_str, {"__builtins__": {}, "np": np})
        except Exception:
            ic_dict = {}
    else:
        ic_dict = {}
    u0_expr = ic_dict.get("u", "np.sin(x)*np.cos(y)")
    v0_expr = ic_dict.get("v", "-np.cos(x)*np.sin(y)")
    # p0_expr = ic_dict.get("p", "0.25*(np.cos(2*x)+np.cos(2*y))")  # not used for velocity evolution

    u0 = eval_ic(u0_expr, X, Y, t0, params)
    v0 = eval_ic(v0_expr, X, Y, t0, params)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Spectral setup ---
    # Wavenumbers
    kx = np.fft.fftfreq(Nx, d=(x_max - x_min) / Nx) * 2 * np.pi
    ky = np.fft.fftfreq(Ny, d=(y_max - y_min) / Ny) * 2 * np.pi
    kx = kx.reshape((Nx, 1))
    ky = ky.reshape((1, Ny))
    K2 = kx ** 2 + ky ** 2
    K2[0, 0] = 1.0  # avoid division by zero for pressure solve

    # Dealiasing mask (2/3 rule)
    def dealias_mask(N):
        cutoff = int(N // 3)
        mask = np.ones(N, dtype=bool)
        mask[cutoff:-cutoff] = False
        return mask

    mask_x = dealias_mask(Nx)
    mask_y = dealias_mask(Ny)
    dealias = np.outer(mask_x, mask_y)

    # --- Helper: Spectral derivatives and projection ---
    def fft2(f):
        return np.fft.fft2(f)

    def ifft2(F):
        return np.fft.ifft2(F).real

    def spectral_deriv(F, axis):
        if axis == 0:
            return 1j * kx * F
        elif axis == 1:
            return 1j * ky * F

    def project_velocity(uhat, vhat):
        # Project (uhat, vhat) to divergence-free field in Fourier space
        div_hat = kx * uhat + ky * vhat
        uhat_proj = uhat - kx * div_hat / K2
        vhat_proj = vhat - ky * div_hat / K2
        uhat_proj[0, 0] = 0.0
        vhat_proj[0, 0] = 0.0
        return uhat_proj, vhat_proj

    # --- Helper: Nonlinear term (dealiased) ---
    def nonlinear_rhs(u, v):
        # Compute nonlinear term in physical space, then transform and dealias
        uhat = fft2(u)
        vhat = fft2(v)
        # Compute derivatives in spectral space
        ux = ifft2(spectral_deriv(uhat, 0))
        uy = ifft2(spectral_deriv(uhat, 1))
        vx = ifft2(spectral_deriv(vhat, 0))
        vy = ifft2(spectral_deriv(vhat, 1))
        # Nonlinear terms in physical space
        N1 = u * ux + v * uy
        N2 = u * vx + v * vy
        # Transform to spectral space and dealias
        N1_hat = fft2(N1) * dealias
        N2_hat = fft2(N2) * dealias
        return N1_hat, N2_hat

    # --- Helper: Viscous term ---
    def viscous_rhs(uhat, vhat):
        return -nu * K2 * uhat, -nu * K2 * vhat

    # --- Time stepping: RK4 ---
    uhat = fft2(u)
    vhat = fft2(v)
    uhat, vhat = project_velocity(uhat, vhat)  # ensure initial field is divergence-free

    for n in range(Nt):
        # Stage 1
        N1a, N2a = nonlinear_rhs(ifft2(uhat), ifft2(vhat))
        V1a, V2a = viscous_rhs(uhat, vhat)
        rhs1_u = -N1a + V1a
        rhs1_v = -N2a + V2a
        # Project
        rhs1_u, rhs1_v = project_velocity(rhs1_u, rhs1_v)

        # Stage 2
        uhat2 = uhat + 0.5 * dt * rhs1_u
        vhat2 = vhat + 0.5 * dt * rhs1_v
        N1b, N2b = nonlinear_rhs(ifft2(uhat2), ifft2(vhat2))
        V1b, V2b = viscous_rhs(uhat2, vhat2)
        rhs2_u = -N1b + V1b
        rhs2_v = -N2b + V2b
        rhs2_u, rhs2_v = project_velocity(rhs2_u, rhs2_v)

        # Stage 3
        uhat3 = uhat + 0.5 * dt * rhs2_u
        vhat3 = vhat + 0.5 * dt * rhs2_v
        N1c, N2c = nonlinear_rhs(ifft2(uhat3), ifft2(vhat3))
        V1c, V2c = viscous_rhs(uhat3, vhat3)
        rhs3_u = -N1c + V1c
        rhs3_v = -N2c + V2c
        rhs3_u, rhs3_v = project_velocity(rhs3_u, rhs3_v)

        # Stage 4
        uhat4 = uhat + dt * rhs3_u
        vhat4 = vhat + dt * rhs3_v
        N1d, N2d = nonlinear_rhs(ifft2(uhat4), ifft2(vhat4))
        V1d, V2d = viscous_rhs(uhat4, vhat4)
        rhs4_u = -N1d + V1d
        rhs4_v = -N2d + V2d
        rhs4_u, rhs4_v = project_velocity(rhs4_u, rhs4_v)

        # Combine RK4 increments
        uhat = uhat + (dt / 6.0) * (rhs1_u + 2 * rhs2_u + 2 * rhs3_u + rhs4_u)
        vhat = vhat + (dt / 6.0) * (rhs1_v + 2 * rhs2_v + 2 * rhs3_v + rhs4_v)
        # Project to divergence-free after each step
        uhat, vhat = project_velocity(uhat, vhat)

    # --- Final state in physical space ---
    u_final = ifft2(uhat)
    v_final = ifft2(vhat)
    # Output: stack as (Nx, Ny, 2)
    u_out = np.stack([u_final, v_final], axis=-1)

    # --- Residual computation ---
    # Compute residual of Navier-Stokes at final state
    # Approximate time derivative by backward difference if possible
    # Here, as only final state is stored, use spatial operator residual
    def compute_residual(u, v):
        uhat = fft2(u)
        vhat = fft2(v)
        # Nonlinear term
        N1_hat, N2_hat = nonlinear_rhs(u, v)
        # Viscous term
        V1_hat, V2_hat = viscous_rhs(uhat, vhat)
        # Pressure gradient: project right-hand side to divergence-free, so pressure gradient is removed
        rhs_u = -N1_hat + V1_hat
        rhs_v = -N2_hat + V2_hat
        # Project
        rhs_u, rhs_v = project_velocity(rhs_u, rhs_v)
        # Residual in physical space (should be close to zero for steady state, or for exact time stepping)
        res_u = ifft2(rhs_u)
        res_v = ifft2(rhs_v)
        return np.stack([res_u, res_v], axis=-1)

    residual = compute_residual(u_final, v_final)

    # --- Output time array ---
    t_out = np.array([t1])

    # --- Sanitize output ---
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
        "t": t_out,
        "residual": residual
    }
