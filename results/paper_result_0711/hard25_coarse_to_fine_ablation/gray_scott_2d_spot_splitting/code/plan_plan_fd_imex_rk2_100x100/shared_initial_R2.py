import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Time stepping ---
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    else:
        t1 = plan.get("time_stepping", {}).get("t_final", 4000.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None and Nt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    elif dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        # Estimate dt for stability (explicit reaction, implicit diffusion)
        # Reaction terms are O(1), so dt <= 1.0 is safe for explicit reaction
        dt = 1.0
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt+1)
    # Only store final state for memory safety

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    safe_ns = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic.get("u", "1.0"), {"np": np}, safe_ns)
    except Exception:
        u0 = np.ones((Nx, Ny))
        u0[(np.abs(X-0.5)<=0.05) & (np.abs(Y-0.5)<=0.05)] = 0.5
    try:
        v0 = eval(ic.get("v", "0.0"), {"np": np}, safe_ns)
    except Exception:
        v0 = np.zeros((Nx, Ny))
        v0[(np.abs(X-0.5)<=0.05) & (np.abs(Y-0.5)<=0.05)] = 0.25
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Helper: periodic Laplacian ---
    def laplacian_periodic(Z):
        return (
            (np.roll(Z, +1, axis=0) - 2*Z + np.roll(Z, -1, axis=0)) / dx**2 +
            (np.roll(Z, +1, axis=1) - 2*Z + np.roll(Z, -1, axis=1)) / dy**2
        )

    # --- IMEX RK2 step (ARS(2,2,2) type) ---
    def imex_rk2_step(u, v, dt):
        # Stage 1: explicit reaction, implicit diffusion
        # u1 = u^n + dt*R(u^n, v^n)
        Ru = -u*v**2 + F*(1-u)
        Rv = u*v**2 - (F+k)*v
        u1 = u + dt*Ru
        v1 = v + dt*Rv

        # Implicit diffusion for u1, v1: (I - dt*D*L) u1 = u + dt*Ru
        # Use FFT for periodic Laplacian inversion
        def implicit_diffusion(U, D):
            # Solve (I - dt*D*L) U_new = U_rhs
            U_hat = np.fft.fft2(U)
            kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
            ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
            KX, KY = np.meshgrid(kx, ky, indexing='ij')
            lap_eig = -(KX**2 + KY**2)
            denom = 1 - dt*D*lap_eig
            # Avoid division by zero at (0,0)
            denom[denom == 0] = 1.0
            U_new_hat = U_hat / denom
            U_new = np.fft.ifft2(U_new_hat).real
            return U_new

        u1 = implicit_diffusion(u1, D_u)
        v1 = implicit_diffusion(v1, D_v)

        # Stage 2: explicit reaction at stage 1, implicit diffusion
        Ru1 = -u1*v1**2 + F*(1-u1)
        Rv1 = u1*v1**2 - (F+k)*v1
        u2_rhs = u + dt*Ru1
        v2_rhs = v + dt*Rv1
        u2 = implicit_diffusion(u2_rhs, D_u)
        v2 = implicit_diffusion(v2_rhs, D_v)

        # Combine for second-order update
        u_new = 0.5*(u + u2)
        v_new = 0.5*(v + v2)
        return u_new, v_new

    # --- Main time stepping loop ---
    for n in range(Nt):
        u, v = imex_rk2_step(u, v, dt)
        # Enforce non-negativity (Gray-Scott can develop negative values due to explicit reaction)
        u = np.clip(u, 0.0, 2.0)
        v = np.clip(v, 0.0, 2.0)

    # --- Residual computation ---
    # Residual for u: u_t - D_u*Delta u + u*v^2 - F*(1-u) = 0
    # Approximate u_t as (u^n - u^{n-1})/dt
    # For the last step, do one backward Euler step for residual
    u_prev, v_prev = u.copy(), v.copy()
    u_prev, v_prev = imex_rk2_step(u_prev, v_prev, -dt)  # step backward
    u_t = (u - u_prev) / dt
    v_t = (v - v_prev) / dt
    lap_u = laplacian_periodic(u)
    lap_v = laplacian_periodic(v)
    Ru = -u*v**2 + F*(1-u)
    Rv = u*v**2 - (F+k)*v
    residual_u = u_t - D_u*lap_u - Ru
    residual_v = v_t - D_v*lap_v - Rv

    # --- Output ---
    # For PDEBench, return u as a 2-channel array: (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)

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
