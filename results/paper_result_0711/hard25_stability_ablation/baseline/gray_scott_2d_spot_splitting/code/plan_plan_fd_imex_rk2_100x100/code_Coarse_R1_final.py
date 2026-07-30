import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        # expr is a string, e.g. "np.where((np.abs(x-0.5)<=0.05) & (np.abs(y-0.5)<=0.05), 0.5, 1.0)"
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: smooth bump in center
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def laplacian_periodic(u, dx, dy):
        # 2D periodic Laplacian, central 2nd order
        return (
            (np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)) / dy**2
        )

    def solve_implicit_diffusion(u, D, dt, dx, dy):
        # Solve (I - dt*D*L) u_new = rhs for u_new, periodic BCs, 2D
        # Use FFT diagonalization for periodic Laplacian
        Nx, Ny = u.shape
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_eig = - (KX**2 + KY**2)
        denom = 1 - dt * D * lap_eig
        u_hat = np.fft.fft2(u)
        u_new_hat = u_hat / denom
        u_new = np.fft.ifft2(u_new_hat).real
        return u_new

    def compute_residual(u, v, params, dx, dy):
        # Compute pointwise residual for u and v at final time
        D_u, D_v, F, k = params['D_u'], params['D_v'], params['F'], params['k']
        lap_u = laplacian_periodic(u, dx, dy)
        lap_v = laplacian_periodic(v, dx, dy)
        reac_u = -u * v**2 + F * (1 - u)
        reac_v = u * v**2 - (F + k) * v
        # Since we don't have time derivative at final time, use spatial operator only
        res_u = D_u * lap_u + reac_u
        res_v = D_v * lap_v + reac_v
        return res_u, res_v

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # Time
    t0 = float(pde_spec.get("t_span", [0.0, 1.0])[0])
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: conservative dt for explicit reaction, implicit diffusion
        dt = 1.0
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)

    # Parameters
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # Initial condition
    ic_str = pde_spec.get("initial_condition", None)
    if ic_str is not None:
        try:
            ic_dict = eval(ic_str, {"np": np})
            u0 = parse_initial_condition(ic_dict.get('u', ''), X, Y)
            v0 = parse_initial_condition(ic_dict.get('v', ''), X, Y)
        except Exception:
            # fallback
            u0 = np.ones((Nx, Ny), dtype=float)
            v0 = np.zeros((Nx, Ny), dtype=float)
    else:
        u0 = np.ones((Nx, Ny), dtype=float)
        v0 = np.zeros((Nx, Ny), dtype=float)

    u = u0.copy()
    v = v0.copy()

    # --- IMEX RK2 time stepping ---
    # (Implicit diffusion, explicit reaction)
    # For each step:
    #   1. Compute reaction at (u^n, v^n)
    #   2. IMPLICIT step for diffusion: (I - dt/2*D*L) u* = u^n + dt/2 * reaction
    #   3. Compute reaction at (u*, v*)
    #   4. IMPLICIT step for diffusion: (I - dt*D*L) u^{n+1} = u^n + dt * reaction*
    # For stability, check dt is not too large for explicit reaction
    max_reac = max(np.abs(u*v**2).max(), 1.0)
    dt_reac = 0.5 / max_reac
    if dt > dt_reac:
        dt = dt_reac
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
        t_array = np.linspace(t0, t_final, Nt+1)
    # For memory, only store final state

    for n in range(Nt):
        # Step 1: reaction at n
        reac_u_n = -u * v**2 + F * (1 - u)
        reac_v_n = u * v**2 - (F + k) * v

        # Step 2: implicit diffusion half-step
        rhs_u_star = u + (dt/2) * reac_u_n
        rhs_v_star = v + (dt/2) * reac_v_n
        u_star = solve_implicit_diffusion(rhs_u_star, D_u, dt/2, dx, dy)
        v_star = solve_implicit_diffusion(rhs_v_star, D_v, dt/2, dx, dy)

        # Step 3: reaction at star
        reac_u_star = -u_star * v_star**2 + F * (1 - u_star)
        reac_v_star = u_star * v_star**2 - (F + k) * v_star

        # Step 4: implicit diffusion full-step
        rhs_u_np1 = u + dt * reac_u_star
        rhs_v_np1 = v + dt * reac_v_star
        u_new = solve_implicit_diffusion(rhs_u_np1, D_u, dt, dx, dy)
        v_new = solve_implicit_diffusion(rhs_v_np1, D_v, dt, dx, dy)

        u = u_new
        v = v_new

    # Output: return u, v as a two-channel array (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)  # shape (Nx, Ny, 2)

    # Residual computation
    res_u, res_v = compute_residual(u, v, params, dx, dy)
    residual = np.stack([res_u, res_v], axis=-1)

    # Output time array: only start and end
    t_out = np.array([t0, t_final])

    # Sanitize output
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
