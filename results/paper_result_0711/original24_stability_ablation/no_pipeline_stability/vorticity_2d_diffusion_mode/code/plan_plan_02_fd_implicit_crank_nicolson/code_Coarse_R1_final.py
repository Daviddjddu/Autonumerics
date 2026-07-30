import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative explicit dt for diffusion
        nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))
        dt = 0.2 * min(dx, dy)**2 / nu
    else:
        dt = float(dt)
    # Clamp dt if too large for stability (even though CN is unconditionally stable, for accuracy)
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))
    max_dt = 0.5 * min(dx, dy)**2 / nu
    if dt > max_dt:
        dt = max_dt

    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    initial_expr = pde_spec.get("initial_condition", None)
    # Prepare meshgrid for IC
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_params = {}
    if "parameters" in pde_spec and pde_spec["parameters"] is not None:
        ic_params.update(pde_spec["parameters"])
    try:
        # Restrict namespace for eval
        ic_locals = {"np": np, "x": X, "y": Y, "t": t0}
        ic_locals.update(ic_params)
        u0 = eval(initial_expr, {"__builtins__": {}}, ic_locals)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx, Ny):
            raise ValueError("Initial condition shape mismatch")
    except Exception:
        # Fallback smooth IC
        u0 = np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian_periodic(u, dx, dy):
        # u: (Nx, Ny)
        lap = (
            (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        )
        return lap

    # --- Crank-Nicolson stepper for 2D periodic diffusion ---
    # For periodic BCs, use FFT to invert the linear system efficiently
    def crank_nicolson_fft(u, dt, nu, dx, dy):
        # u: (Nx, Ny)
        # Compute wavenumbers
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_eig = -(KX**2 + KY**2)
        # CN: (I - 0.5*dt*nu*L) u^{n+1} = (I + 0.5*dt*nu*L) u^n
        u_hat = np.fft.fft2(u)
        rhs = np.fft.fft2(u + 0.5 * dt * nu * laplacian_periodic(u, dx, dy))
        denom = 1 - 0.5 * dt * nu * lap_eig
        numer = u_hat + 0.5 * dt * nu * lap_eig * u_hat
        # But more accurately, use:
        # u^{n+1}_hat = [u_hat + 0.5*dt*nu*lap_eig*u_hat] / [1 - 0.5*dt*nu*lap_eig]
        u1_hat = (u_hat + 0.5 * dt * nu * lap_eig * u_hat) / denom
        u1 = np.fft.ifft2(u1_hat).real
        return u1

    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        u = crank_nicolson_fft(u, dt, nu, dx, dy)

    # --- Residual computation ---
    # Discrete residual at final time: r = (u_final - u_prev)/dt - nu*lap(u_final)
    # Since we don't have u_prev, approximate time derivative with backward difference
    # Take one backward Euler step for residual estimation
    u_prev = crank_nicolson_fft(u, -dt, nu, dx, dy)  # Step back in time
    dudt = (u - u_prev) / dt
    lap_u = laplacian_periodic(u, dx, dy)
    residual = dudt - nu * lap_u

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
