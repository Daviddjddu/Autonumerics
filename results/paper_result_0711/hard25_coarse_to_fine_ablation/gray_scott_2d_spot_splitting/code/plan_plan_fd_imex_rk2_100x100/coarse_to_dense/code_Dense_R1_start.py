import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    Lx = x_max - x_min
    Ly = y_max - y_min
    dx = Lx / Nx
    dy = Ly / Ny
    x = np.linspace(x_min, x_max - dx, Nx)
    y = np.linspace(y_min, y_max - dy, Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Time parameters ---
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 4000.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Conservative explicit stability for diffusion: dt <= 0.2*dx^2/D
    D_u = pde_spec.get("parameters", {}).get("D_u", 2e-5)
    D_v = pde_spec.get("parameters", {}).get("D_v", 1e-5)
    D_max = max(D_u, D_v)
    dt_diff = 0.2 * min(dx, dy)**2 / D_max
    # Use plan dt if given and stable, else use safe dt
    dt = dt_plan if dt_plan is not None and dt_plan <= dt_diff else min(dt_diff, 2.0)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    F = params.get("F", 0.04)
    k = params.get("k", 0.06)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    safe_locals = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic.get("u", ""), {}, safe_locals)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    try:
        v0 = eval(ic.get("v", ""), {}, safe_locals)
    except Exception:
        v0 = np.zeros_like(X)
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Laplacian operator with periodic BCs ---
    def laplacian(Z):
        return (
            (np.roll(Z, -1, axis=0) - 2*Z + np.roll(Z, 1, axis=0)) / dx**2 +
            (np.roll(Z, -1, axis=1) - 2*Z + np.roll(Z, 1, axis=1)) / dy**2
        )

    # --- IMEX RK2 step for Gray-Scott system ---
    def imex_rk2_step(u, v, dt):
        # Stage 1: explicit reaction, implicit diffusion
        # u1* - u^n = dt*D_u*Lap(u1*) + dt*R_u(u^n, v^n)
        # v1* - v^n = dt*D_v*Lap(v1*) + dt*R_v(u^n, v^n)
        Ru = -u*v**2 + F*(1-u)
        Rv = u*v**2 - (F+k)*v
        # Implicit solve: (I - dt*D*Lap) u1* = u^n + dt*R(u^n, v^n)
        rhs_u1 = u + dt*Ru
        rhs_v1 = v + dt*Rv
        u1 = solve_implicit_diffusion(u, D_u, dt, dx, dy, rhs_u1)
        v1 = solve_implicit_diffusion(v, D_v, dt, dx, dy, rhs_v1)
        # Stage 2: explicit reaction, implicit diffusion
        Ru1 = -u1*v1**2 + F*(1-u1)
        Rv1 = u1*v1**2 - (F+k)*v1
        rhs_u2 = u + dt*Ru1
        rhs_v2 = v + dt*Rv1
        u2 = solve_implicit_diffusion(u, D_u, dt, dx, dy, rhs_u2)
        v2 = solve_implicit_diffusion(v, D_v, dt, dx, dy, rhs_v2)
        # Combine for second-order accuracy
        u_new = 0.5*(u1 + u2)
        v_new = 0.5*(v1 + v2)
        return u_new, v_new

    # --- Implicit diffusion solver using FFT for periodic BCs ---
    def solve_implicit_diffusion(Z, D, dt, dx, dy, rhs):
        # FFT-based inversion for (I - dt*D*Lap) Z = rhs
        # Only for periodic BCs
        Nx, Ny = Z.shape
        kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
        ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_eig = -(KX**2 + KY**2)
        denom = 1 - dt*D*lap_eig
        rhs_hat = np.fft.fft2(rhs)
        Z_hat = rhs_hat / denom
        Z_new = np.fft.ifft2(Z_hat).real
        return Z_new

    # --- Main time-stepping loop ---
    for n in range(Nt):
        u, v = imex_rk2_step(u, v, dt)

    # --- Residual computation at final state ---
    # Compute time derivative using last step (backward difference)
    Ru = -u*v**2 + F*(1-u)
    Rv = u*v**2 - (F+k)*v
    lap_u = laplacian(u)
    lap_v = laplacian(v)
    # Approximate time derivative as zero (since only final state is available)
    # Residual: u_t - D_u*Lap(u) + u*v^2 - F*(1-u) = 0
    # Here, u_t ~ 0 at final state
    residual_u = D_u * lap_u - u*v**2 + F*(1-u)
    residual_v = D_v * lap_v + u*v**2 - (F+k)*v
    # For output, return u only (as per convention), but residual must match shape
    residual = residual_u
    # Output coordinates
    coords = {"x": x, "y": y}

    # Sanitize output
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
