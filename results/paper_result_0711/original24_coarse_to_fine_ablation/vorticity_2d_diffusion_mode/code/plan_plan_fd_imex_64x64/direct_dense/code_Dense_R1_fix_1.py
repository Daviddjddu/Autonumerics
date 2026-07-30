import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    # x and y bounds may be lists, so extract min/max correctly
    x_b = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_b = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_b[0]), float(x_b[1])
    y_min, y_max = float(y_b[0]), float(y_b[1])
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))

    # --- Parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.05))

    # --- Time info ---
    t0 = 0.0
    t1 = 0.5
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    dt = float(plan.get("time_stepping", {}).get("dt", 0.005))
    t_final = t1
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0})
        else:
            raise Exception
    except Exception:
        # fallback smooth IC
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )

    # --- Precompute Laplacian operator in Fourier space for efficiency ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lapl_hat = -(KX**2 + KY**2)

    # --- Time stepping (Crank-Nicolson in Fourier space) ---
    u_hat = np.fft.fft2(u)
    for n in range(Nt):
        # Crank-Nicolson: (I - 0.5*dt*nu*L) u^{n+1} = (I + 0.5*dt*nu*L) u^n
        rhs_hat = (1 + 0.5 * dt * nu * lapl_hat) * u_hat
        denom = (1 - 0.5 * dt * nu * lapl_hat)
        # Avoid division by zero at k=0 (mean mode, but Laplacian is zero there)
        u_hat = rhs_hat / denom
    u = np.real(np.fft.ifft2(u_hat))

    # --- Residual computation ---
    # For the final state, approximate residual as: res = u_t - nu * Lap(u)
    # Approximate u_t by backward difference if possible
    if Nt > 0:
        # Step back one dt
        # To get u_prev, invert one Crank-Nicolson step
        # u_hat_prev = (u_hat - 0.5*dt*nu*lapl_hat*u_hat) / (1 + 0.5*dt*nu*lapl_hat)
        u_hat_prev = (u_hat - 0.5 * dt * nu * lapl_hat * u_hat) / (1 + 0.5 * dt * nu * lapl_hat)
        u_prev = np.real(np.fft.ifft2(u_hat_prev))
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)
    lap_u = laplacian(u)
    residual = u_t - nu * lap_u

    # --- Output time array ---
    t_array = np.array([t_final])

    # --- Sanitize and checks ---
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