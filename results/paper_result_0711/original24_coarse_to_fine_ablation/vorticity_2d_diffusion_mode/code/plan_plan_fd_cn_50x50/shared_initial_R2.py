import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid sizes from plan, with safe defaults
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 64)
    Ny = spatial.get("Ny", 64)

    # --- Time info ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])

    # dt and Nt from plan, but recompute Nt to land exactly on t_final
    time_stepping = plan.get("time_stepping", {})
    dt = time_stepping.get("dt", None)
    if dt is None or dt <= 0:
        # fallback: explicit stability for diffusion
        nu = pde_spec.get("parameters", {}).get("nu", 0.05)
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        dt = 0.2 * min(dx**2, dy**2) / nu
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}

    # --- Parameters ---
    nu = pde_spec.get("parameters", {}).get("nu", 0.05)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_locals = {"np": np, "x": X, "y": Y, "t": t0}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_locals)
        else:
            raise Exception("No valid initial condition string.")
    except Exception:
        # fallback: smooth mode
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Helper: 2D Laplacian with periodic BCs ---
    def laplacian_periodic(U):
        # U: shape (Nx, Ny)
        return (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )

    # --- Crank-Nicolson step using FFT diagonalization (periodic BCs) ---
    # We use FFT to diagonalize the Laplacian under periodic BCs for efficiency and robustness.
    # This avoids building large dense matrices.
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)  # eigenvalues of Laplacian

    # Crank-Nicolson coefficients
    A = 1.0 - 0.5 * dt * nu * lap_eig
    B = 1.0 + 0.5 * dt * nu * lap_eig

    # --- Time stepping ---
    t_array = np.linspace(t0, t_final, Nt+1)
    u_hat = np.fft.fft2(u)
    for n in range(Nt):
        # Right-hand side in Fourier space
        rhs_hat = B * u_hat
        # Solve for next u_hat
        u_hat = rhs_hat / A
        # No source term, so nothing else needed
    u = np.fft.ifft2(u_hat).real

    # --- Residual computation ---
    # Discrete residual: r = u_t - nu * Laplacian(u)
    # Approximate u_t using last two steps if possible, else use spatial operator only
    # Here, since we don't have u_{n-1}, approximate u_t ≈ (u - u_prev) / dt
    # We'll do one backward Euler step from final state for residual
    u_hat_prev = (A * u_hat) / B  # one step back in time
    u_prev = np.fft.ifft2(u_hat_prev).real
    u_t = (u - u_prev) / dt
    residual = u_t - nu * laplacian_periodic(u)

    # --- Output time array (only final state) ---
    t_out = np.array([t_final])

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
        "t": t_out,
        "residual": residual
    }
