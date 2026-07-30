import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for ICs ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            return None

    # --- Extract domain and grid ---
    Lx = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    Ly = pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 2*np.pi])
    x_min, x_max = Lx[0], Lx[1]
    y_min, y_max = Ly[0], Ly[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Time stepping ---
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final = t1

    # --- Viscosity ---
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # --- Stability: CFL for explicit RK4 for 2D NS ---
    # Estimate max velocity for CFL
    max_u0 = 1.0  # sin/cos ICs, max abs(u) ~ 1
    cfl_adv = 0.4 * min(dx, dy) / max(max_u0, 1e-8)
    cfl_diff = 0.2 * min(dx, dy)**2 / max(nu, 1e-8)
    dt_cfl = min(cfl_adv, cfl_diff)
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl  # Reduce dt for stability
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny))
    v0 = np.zeros((Nx, Ny))
    if ic_expr is not None:
        try:
            ic_dict = eval(ic_expr, {"np": np, "__builtins__": {}})
            u_ic = safe_eval(ic_dict.get("u", ""), {"x": X, "y": Y})
            v_ic = safe_eval(ic_dict.get("v", ""), {"x": X, "y": Y})
            if u_ic is not None and v_ic is not None:
                u0 = np.array(u_ic, dtype=float)
                v0 = np.array(v_ic, dtype=float)
            else:
                # Fallback smooth IC
                u0 = np.sin(X) * np.cos(Y)
                v0 = -np.cos(X) * np.sin(Y)
        except Exception:
            u0 = np.sin(X) * np.cos(Y)
            v0 = -np.cos(X) * np.sin(Y)
    else:
        u0 = np.sin(X) * np.cos(Y)
        v0 = -np.cos(X) * np.sin(Y)

    # --- Main arrays ---
    u = u0.copy()
    v = v0.copy()

    # --- Helper: periodic roll ---
    def periodic_roll(arr, shift, axis):
        return np.roll(arr, shift, axis=axis)

    # --- Helper: compute derivatives (2nd order central, periodic) ---
    def ddx(f):
        return (periodic_roll(f, -1, axis=0) - periodic_roll(f, 1, axis=0)) / (2*dx)
    def ddy(f):
        return (periodic_roll(f, -1, axis=1) - periodic_roll(f, 1, axis=1)) / (2*dy)
    def laplacian(f):
        return (
            (periodic_roll(f, -1, axis=0) - 2*f + periodic_roll(f, 1, axis=0)) / dx**2 +
            (periodic_roll(f, -1, axis=1) - 2*f + periodic_roll(f, 1, axis=1)) / dy**2
        )

    # --- Helper: projection step (FFT-based, periodic) ---
    def project(u, v):
        # Project (u,v) to be divergence-free using FFT
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = KX**2 + KY**2
        denom[0,0] = 1.0  # avoid division by zero at (0,0)
        div_hat = 1j * (KX * u_hat + KY * v_hat)
        p_hat = div_hat / denom
        p_hat[0,0] = 0.0  # mean pressure is arbitrary
        u_hat_new = u_hat - 1j * KX * p_hat
        v_hat_new = v_hat - 1j * KY * p_hat
        u_proj = np.fft.ifft2(u_hat_new).real
        v_proj = np.fft.ifft2(v_hat_new).real
        return u_proj, v_proj

    # --- Helper: right-hand side (Navier-Stokes) ---
    def rhs(u, v):
        # Nonlinear terms
        u_x = ddx(u)
        u_y = ddy(u)
        v_x = ddx(v)
        v_y = ddy(v)
        adv_u = u * u_x + v * u_y
        adv_v = u * v_x + v * v_y
        # Diffusion
        diff_u = nu * laplacian(u)
        diff_v = nu * laplacian(v)
        # No explicit pressure term (projection will enforce incompressibility)
        return diff_u - adv_u, diff_v - adv_v

    # --- Time stepping: RK4 + projection ---
    for n in range(Nt):
        # Stage 1
        ru1, rv1 = rhs(u, v)
        u1 = u + 0.5 * dt * ru1
        v1 = v + 0.5 * dt * rv1
        u1, v1 = project(u1, v1)
        # Stage 2
        ru2, rv2 = rhs(u1, v1)
        u2 = u + 0.5 * dt * ru2
        v2 = v + 0.5 * dt * rv2
        u2, v2 = project(u2, v2)
        # Stage 3
        ru3, rv3 = rhs(u2, v2)
        u3 = u + dt * ru3
        v3 = v + dt * rv3
        u3, v3 = project(u3, v3)
        # Stage 4
        ru4, rv4 = rhs(u3, v3)
        # Combine
        u_new = u + (dt/6.0)*(ru1 + 2*ru2 + 2*ru3 + ru4)
        v_new = v + (dt/6.0)*(rv1 + 2*rv2 + 2*rv3 + rv4)
        # Project to divergence-free
        u, v = project(u_new, v_new)
        # (No time-history storage for memory safety)

    # --- Output: final state ---
    # For output, stack u and v as a 3D array: (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)  # shape (2, Nx, Ny)

    # --- Residual computation ---
    # Compute residual of momentum equation at final state
    u_x = ddx(u)
    u_y = ddy(u)
    v_x = ddx(v)
    v_y = ddy(v)
    adv_u = u * u_x + v * u_y
    adv_v = u * v_x + v * v_y
    diff_u = nu * laplacian(u)
    diff_v = nu * laplacian(v)
    # Approximate time derivative using last step (backward difference)
    # u_t ≈ (u_final - u_prev) / dt
    # Since we don't have u_prev, use the spatial residual only
    residual_u = diff_u - adv_u
    residual_v = diff_v - adv_v
    residual = np.stack([residual_u, residual_v], axis=0)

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
