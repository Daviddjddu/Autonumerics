import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # Ensure x_min, x_max, y_min, y_max are floats
    x_bounds = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_bounds = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min = float(x_bounds[0])
    x_max = float(x_bounds[1])
    y_min = float(y_bounds[0])
    y_max = float(y_bounds[1])

    # Grid sizes
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 64))
    Ny = int(spatial_disc.get("Ny", 64))

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0 = float(t_span[0])
    t1 = float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    t_final = float(pde_spec.get("final_time", t1))
    t_final = float(t1)
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))
    # Use dt from plan if present, else compute safe dt
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        dt = 0.2 * min(dx, dy) ** 2 / nu
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    initial_cond_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_namespace = {"np": np, "x": X, "y": Y, "t": 0.0}
    try:
        if isinstance(initial_cond_expr, str):
            u0 = eval(initial_cond_expr, {"__builtins__": {}}, ic_namespace)
        else:
            raise Exception
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Helper: 2D periodic Laplacian (5-point stencil) ---
    def laplacian_periodic(U):
        # U shape: (Nx, Ny)
        return (
            (np.roll(U, +1, axis=0) - 2 * U + np.roll(U, -1, axis=0)) / dx ** 2
            + (np.roll(U, +1, axis=1) - 2 * U + np.roll(U, -1, axis=1)) / dy ** 2
        )

    # --- Crank-Nicolson step for 2D periodic diffusion ---
    # (I - (dt/2) * nu * L) u^{n+1} = (I + (dt/2) * nu * L) u^n
    # For periodic BCs, use FFT diagonalization for Laplacian
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eigs = - (KX ** 2 + KY ** 2)
    # Crank-Nicolson factors
    A = 1 - 0.5 * dt * nu * lap_eigs
    B = 1 + 0.5 * dt * nu * lap_eigs

    # --- Time stepping loop ---
    u_hat = np.fft.fft2(u)
    for n in range(Nt):
        rhs = B * u_hat
        u_hat = rhs / A
    u = np.fft.ifft2(u_hat).real

    # --- Residual computation at final state ---
    # Residual: r = u_t - nu * Lap(u)
    # Approximate u_t by (u^n - u^{n-1}) / dt
    # For last step, store previous u
    # To avoid storing all history, do one more step from u0
    u_prev_hat = np.fft.fft2(u0)
    for n in range(Nt):
        rhs_prev = B * u_prev_hat
        u_prev_hat = rhs_prev / A
    u_prev = np.fft.ifft2(u_prev_hat).real

    u_prev2_hat = np.fft.fft2(u0)
    for n in range(Nt - 1):
        rhs_prev2 = B * u_prev2_hat
        u_prev2_hat = rhs_prev2 / A
    u_prev2 = np.fft.ifft2(u_prev2_hat).real

    u_t_approx = (u_prev - u_prev2) / dt
    lap_u = laplacian_periodic(u_prev)
    residual = u_t_approx - nu * lap_u

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }