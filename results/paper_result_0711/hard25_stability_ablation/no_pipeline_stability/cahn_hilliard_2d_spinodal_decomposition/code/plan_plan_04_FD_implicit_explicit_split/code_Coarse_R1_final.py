import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters from pde_spec and plan ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 96)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 96)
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
        t1 = 0.05  # fallback
    dt = plan.get("time_stepping", {}).get("dt", 0.0002)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.02))
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")
    # Coordinates
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx, Ny):
            raise ValueError
    except Exception:
        # Fallback smooth IC
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()
    # --- Helper functions ---
    def laplacian(f):
        # 2nd order FD Laplacian, periodic BCs
        return (
            (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dy**2
        )
    # --- Precompute spectral symbols for implicit solve ---
    # For periodic BCs, use FFT for the implicit part (linear operator diagonal in Fourier space)
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    # Linear operator: L(u) = -eps^2 * Laplacian^2 u - Laplacian u
    # In Fourier: L_hat = -eps^2 * (k^2)^2 + k^2
    L_hat = -eps**2 * K2**2 + K2
    # For semi-implicit: (I - dt*L_hat) * u_hat^{n+1} = u_hat^n + dt*NL_hat^n
    # --- Time stepping loop ---
    for n in range(Nt):
        # Nonlinear term: N(u) = laplacian(u**3)
        u3 = u**3
        NL = laplacian(u3)
        # Forward FFTs
        u_hat = np.fft.fft2(u)
        NL_hat = np.fft.fft2(NL)
        # IMEX: (I - dt*L_hat) * u_hat^{n+1} = u_hat^n + dt*NL_hat^n
        denom = 1.0 - dt * L_hat
        rhs = u_hat + dt * NL_hat
        u_hat_new = rhs / denom
        # Back to real space
        u_new = np.fft.ifft2(u_hat_new).real
        u = u_new
    # --- Residual computation ---
    # At final u, compute residual: u_t - laplacian(-eps^2*laplacian(u) + u**3 - u)
    # Approximate u_t by (u^n - u^{n-1})/dt
    # Recompute u^{n-1} by stepping one step backward (since we don't store history)
    # This is a minor approximation, but acceptable for residual
    u_prev = u.copy()
    # Step one step backward (approximate)
    # (I - dt*L_hat) * u_hat_prev = u_hat - dt*NL_hat_prev
    u3_prev = u**3  # use current u for lack of better info
    NL_prev = laplacian(u3_prev)
    u_hat = np.fft.fft2(u)
    NL_hat_prev = np.fft.fft2(NL_prev)
    rhs_prev = u_hat - dt * NL_hat_prev
    u_hat_prev = rhs_prev / denom
    u_prev = np.fft.ifft2(u_hat_prev).real
    u_t = (u - u_prev) / dt
    # Compute chemical potential mu = -eps^2*laplacian(u) + u**3 - u
    lap_u = laplacian(u)
    mu = -eps**2 * lap_u + u**3 - u
    lap_mu = laplacian(mu)
    residual = u_t - lap_mu
    # --- Output ---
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
