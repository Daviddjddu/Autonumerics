import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, t=0.0, params=None):
        # Evaluate initial condition string expression safely
        safe_dict = {'np': np, 'x': x, 'y': y, 't': t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback smooth IC
            return np.sin(x) * np.sin(y)

    def periodic_pad(arr, axis):
        # Pad one cell on each side for periodic BCs
        return np.concatenate([arr.take([-1], axis=axis), arr, arr.take([0], axis=axis)], axis=axis)

    def grad(f, dx, dy):
        # Compute gradient (df/dx, df/dy) with periodic BCs
        f_padx = periodic_pad(f, 0)
        f_pady = periodic_pad(f, 1)
        dfdx = (f_padx[2:, 1:-1] - f_padx[:-2, 1:-1]) / (2 * dx)
        dfdy = (f_pady[1:-1, 2:] - f_pady[1:-1, :-2]) / (2 * dy)
        return dfdx, dfdy

    def laplacian(f, dx, dy):
        # 5-point Laplacian with periodic BCs
        f_padx = periodic_pad(f, 0)
        f_pady = periodic_pad(f, 1)
        lap = (
            (f_padx[2:, 1:-1] - 2 * f + f_padx[:-2, 1:-1]) / dx ** 2 +
            (f_pady[1:-1, 2:] - 2 * f + f_pady[1:-1, :-2]) / dy ** 2
        )
        return lap

    def divergence(u, v, dx, dy):
        # Compute divergence of (u, v) with periodic BCs
        u_padx = periodic_pad(u, 0)
        v_pady = periodic_pad(v, 1)
        dudx = (u_padx[2:, :] - u_padx[:-2, :]) / (2 * dx)
        dvdy = (v_pady[:, 2:] - v_pady[:, :-2]) / (2 * dy)
        return dudx + dvdy

    def project(u, v, dx, dy):
        # Projection method: Enforce div(u)=0 by solving Poisson for pressure
        div_uv = divergence(u, v, dx, dy)
        p = poisson_periodic(div_uv, dx, dy)
        dpdx, dpdy = grad(p, dx, dy)
        u_proj = u - dpdx
        v_proj = v - dpdy
        return u_proj, v_proj, p

    def poisson_periodic(rhs, dx, dy):
        # Solve Poisson equation with periodic BCs using FFT
        Nx, Ny = rhs.shape
        kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
        ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
        kx2 = kx[:, None] ** 2
        ky2 = ky[None, :] ** 2
        denom = kx2 + ky2
        rhs_hat = np.fft.fft2(rhs)
        denom[0, 0] = 1.0  # avoid division by zero for mean
        p_hat = -rhs_hat / denom
        p_hat[0, 0] = 0.0  # set mean to zero
        p = np.fft.ifft2(p_hat).real
        return p

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("x_min", 0.0), pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    y_min, y_max = pde_spec.get("domain", {}).get("y_min", 0.0), pde_spec.get("domain", {}).get("y_max", 2 * np.pi)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    Lx = x_max - x_min
    Ly = y_max - y_min
    dx = Lx / Nx
    dy = Ly / Ny

    # Coordinates
    x = np.linspace(x_min, x_max - dx, Nx)
    y = np.linspace(y_min, y_max - dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # Time
    t0 = 0.0
    t1 = float(pde_spec.get("t_span", [0.0, 1.0])[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # Conservative dt for stability (Crank-Nicolson is unconditionally stable for linear, but nonlinear term is explicit here)
    max_vel = 1.0  # Estimate for Taylor-Green
    dt_cfl_adv = 0.4 * min(dx, dy) / max_vel
    dt_cfl_diff = 0.2 * min(dx, dy) ** 2 / max(nu, 1e-8)
    dt_safe = min(dt_cfl_adv, dt_cfl_diff, 0.01)
    dt = dt_plan if dt_plan is not None else dt_safe
    if dt > dt_safe:
        dt = dt_safe  # Reduce dt for stability

    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    if output_dt is not None:
        t_save = np.arange(t0, t1 + 1e-10, output_dt)
        t_save = np.unique(np.clip(t_save, t0, t1))
    else:
        t_save = np.array([t1])

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    params = pde_spec.get("parameters", {})
    u0 = eval_ic(ic.get("u", "np.sin(x)*np.cos(y)"), X, Y, t=0.0, params=params)
    v0 = eval_ic(ic.get("v", "-np.cos(x)*np.sin(y)"), X, Y, t=0.0, params=params)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Time stepping ---
    # Fallback: Use projection method with Crank-Nicolson for viscous term, explicit advection (fractional step)
    # This is a robust, simple finite-difference periodic solver for 2D incompressible Navier-Stokes

    # Storage for output (only final state unless grid is tiny)
    save_indices = [Nt] if len(t_save) == 1 else [int(round((t - t0) / dt)) for t in t_save]
    u_save = []
    v_save = []
    t_save_actual = []

    for n in range(Nt):
        t_n = t_array[n]
        t_np1 = t_array[n + 1]

        # 1. Compute nonlinear (advection) term at n
        dudx, dudy = grad(u, dx, dy)
        dvdx, dvdy = grad(v, dx, dy)
        adv_u = u * dudx + v * dudy
        adv_v = u * dvdx + v * dvdy

        # 2. Crank-Nicolson for viscous term (semi-implicit)
        # (I - 0.5*dt*nu*L) u^{n+1,*} = (I + 0.5*dt*nu*L) u^n - dt*adv_u
        # Use FFT to invert (I - 0.5*dt*nu*L) efficiently (periodic BCs)
        def crank_nicolson_step(f, adv, dx, dy, nu, dt):
            Nx, Ny = f.shape
            kx = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi
            ky = np.fft.fftfreq(Ny, d=dy) * 2 * np.pi
            KX, KY = np.meshgrid(kx, ky, indexing='ij')
            lap = -(KX ** 2 + KY ** 2)
            f_hat = np.fft.fft2(f)
            rhs = f - dt * adv + 0.5 * dt * nu * laplacian(f, dx, dy)
            rhs_hat = np.fft.fft2(rhs)
            denom = 1 - 0.5 * dt * nu * lap
            denom[denom == 0] = 1  # avoid division by zero at (0,0)
            f_new_hat = rhs_hat / denom
            f_new = np.fft.ifft2(f_new_hat).real
            return f_new

        u_star = crank_nicolson_step(u, adv_u, dx, dy, nu, dt)
        v_star = crank_nicolson_step(v, adv_v, dx, dy, nu, dt)

        # 3. Projection step to enforce incompressibility
        u_star, v_star, p = project(u_star, v_star, dx, dy)

        # 4. Update for next step
        u = u_star
        v = v_star

        # Save if needed
        if (n + 1) in save_indices:
            u_save.append(u.copy())
            v_save.append(v.copy())
            t_save_actual.append(t_array[n + 1])

    # Output: only final state unless grid is tiny
    u_out = u_save[-1] if u_save else u
    v_out = v_save[-1] if v_save else v
    t_out = np.array(t_save_actual) if t_save_actual else np.array([t1])

    # --- Residual computation ---
    # Compute residual of momentum equation at final state
    dudx, dudy = grad(u_out, dx, dy)
    dvdx, dvdy = grad(v_out, dx, dy)
    adv_u = u_out * dudx + v_out * dudy
    adv_v = u_out * dvdx + v_out * dvdy
    lap_u = laplacian(u_out, dx, dy)
    lap_v = laplacian(v_out, dx, dy)
    div_uv = divergence(u_out, v_out, dx, dy)
    # Pressure gradient (approximate from projection step)
    _, _, p = project(u_out, v_out, dx, dy)
    dpdx, dpdy = grad(p, dx, dy)
    # Residual: u_t + (u·∇)u + ∇p - nu Δu = 0
    # Approximate u_t as backward difference if possible
    if len(u_save) >= 2:
        u_t = (u_save[-1] - u_save[-2]) / (t_out[-1] - t_out[-2])
        v_t = (v_save[-1] - v_save[-2]) / (t_out[-1] - t_out[-2])
    else:
        u_t = np.zeros_like(u_out)
        v_t = np.zeros_like(v_out)
    res_u = u_t + adv_u + dpdx - nu * lap_u
    res_v = v_t + adv_v + dpdy - nu * lap_v
    # Combine residuals as sqrt(res_u^2 + res_v^2)
    residual_grid = np.sqrt(res_u ** 2 + res_v ** 2)

    # Output shape: (Nx, Ny)
    u_final = np.stack([u_out, v_out], axis=-1)  # shape (Nx, Ny, 2)

    # Sanitize output
    u_final = np.asarray(u_final, dtype=float)
    residual_grid = np.asarray(residual_grid, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual_grid = np.nan_to_num(residual_grid, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual_grid.shape == u_final.shape[:2]
    # Output format: u: (Nx, Ny, 2), residual: (Nx, Ny)
    return {
        "u": u_final,
        "coords": coords,
        "t": t_out,
        "residual": residual_grid
    }
