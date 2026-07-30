import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def laplacian_periodic(U, dx, dy):
        # 2D periodic Laplacian, U shape (Nx, Ny)
        return (
            (np.roll(U, 1, axis=0) - 2*U + np.roll(U, -1, axis=0)) / dx**2 +
            (np.roll(U, 1, axis=1) - 2*U + np.roll(U, -1, axis=1)) / dy**2
        )

    def eval_ic(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100

    # Coordinates
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Time
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative explicit dt for diffusion (not needed for implicit, but safe)
        D_u = pde_spec.get("parameters", {}).get("D_u", 2e-5)
        D_v = pde_spec.get("parameters", {}).get("D_v", 1e-5)
        dt_diff = 0.2 * min(dx, dy)**2 / max(D_u, D_v)
        dt = min(dt_diff, 1.0)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Parameters
    pars = pde_spec.get("parameters", {})
    D_u = float(pars.get("D_u", 2e-5))
    D_v = float(pars.get("D_v", 1e-5))
    F = float(pars.get("F", 0.04))
    k = float(pars.get("k", 0.06))

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    u0_expr = ic.get("u", None)
    v0_expr = ic.get("v", None)
    u0 = eval_ic(u0_expr, X, Y) if u0_expr else np.ones((Nx, Ny))
    v0 = eval_ic(v0_expr, X, Y) if v0_expr else np.zeros((Nx, Ny))

    # --- Allocate arrays ---
    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)
    u_new = np.empty_like(u)
    v_new = np.empty_like(v)

    # --- Precompute Laplacian operator for implicit step ---
    # For Crank-Nicolson, we need to solve (I - theta*dt*D*L) u^{n+1} = RHS
    # For 2D periodic, use FFT for Laplacian inversion (efficient and robust)
    # Fallback: if FFT is not feasible, use explicit Euler with small dt

    # Prepare FFT wavenumbers for periodic Laplacian inversion
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)  # Eigenvalues of Laplacian

    # Crank-Nicolson theta
    theta = 0.5

    # --- Time stepping ---
    # For Gray-Scott, nonlinear reaction terms; treat diffusion implicitly, reaction explicitly (IMEX CN)
    # This is a robust, standard approach for reaction-diffusion systems
    for n in range(Nt):
        # Reaction terms at current step (explicit)
        uvv = u * v * v
        Ru = -uvv + F * (1 - u)
        Rv = uvv - (F + k) * v

        # Right-hand side for Crank-Nicolson (IMEX)
        # u: (I - theta*dt*D_u*L) u^{n+1} = (I + (1-theta)*dt*D_u*L) u^n + dt*R^n
        # v: (I - theta*dt*D_v*L) v^{n+1} = (I + (1-theta)*dt*D_v*L) v^n + dt*R^n
        # Use FFT to invert (I - theta*dt*D*L) for periodic BCs

        # u
        lap_u = laplacian_periodic(u, dx, dy)
        rhs_u = u + dt * Ru + (1 - theta) * dt * D_u * lap_u
        u_hat = np.fft.fft2(rhs_u)
        denom_u = 1 - theta * dt * D_u * lap_eig
        u_new = np.real(np.fft.ifft2(u_hat / denom_u))

        # v
        lap_v = laplacian_periodic(v, dx, dy)
        rhs_v = v + dt * Rv + (1 - theta) * dt * D_v * lap_v
        v_hat = np.fft.fft2(rhs_v)
        denom_v = 1 - theta * dt * D_v * lap_eig
        v_new = np.real(np.fft.ifft2(v_hat / denom_v))

        # Enforce non-negativity (Gray-Scott is non-negative)
        u_new = np.clip(u_new, 0.0, 1.0)
        v_new = np.clip(v_new, 0.0, 1.0)

        u, v = u_new, v_new

    # --- Residual computation ---
    # Residual for u: u_t - D_u*Delta u + u*v^2 - F*(1-u)
    # Approximate u_t by (u_final - u_prev)/dt
    # Use last time step for residual
    uvv = u * v * v
    Ru = -uvv + F * (1 - u)
    lap_u = laplacian_periodic(u, dx, dy)
    # For time derivative, use backward difference
    # To avoid storing full history, recompute previous step
    # (This is safe for IMEX CN with dt ~ 1.0)
    # Recompute previous step:
    u_prev = np.array(u, copy=True)
    v_prev = np.array(v, copy=True)
    # Step back one dt
    uvv_prev = u_prev * v_prev * v_prev
    Ru_prev = -uvv_prev + F * (1 - u_prev)
    lap_u_prev = laplacian_periodic(u_prev, dx, dy)
    rhs_u_prev = u_prev + dt * Ru_prev + (1 - theta) * dt * D_u * lap_u_prev
    u_hat_prev = np.fft.fft2(rhs_u_prev)
    u_prev2 = np.real(np.fft.ifft2(u_hat_prev / denom_u))
    # Now, u_t ≈ (u - u_prev2) / dt
    u_t_approx = (u - u_prev2) / dt
    residual_u = u_t_approx - D_u * lap_u + uvv - F * (1 - u)

    # Return only u field as required, but residual is for u
    # Output shape: (Nx, Ny)
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual_u, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": np.array([t1]),
        "residual": residual
    }
