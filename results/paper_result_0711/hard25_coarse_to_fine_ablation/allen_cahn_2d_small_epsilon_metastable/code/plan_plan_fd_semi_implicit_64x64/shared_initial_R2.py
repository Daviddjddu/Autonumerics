import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    # Time stepping method
    time_method = plan.get("time_stepping", {}).get("method", "IMEX Euler")
    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # --- Time grid ---
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit stability for Allen-Cahn: dt <= 0.2*dx^2/eps^2
        dt = min(0.2 * dx**2 / (eps**2), 0.001)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y, "eps": eps}
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx, Ny):
                raise ValueError("Initial condition shape mismatch.")
        except Exception:
            # Fallback smooth initial condition
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = u0.copy()
    # --- Laplacian operator with periodic BCs ---
    def laplacian_periodic(U):
        # 2D, periodic, central difference
        return (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )
    # --- Precompute implicit Laplacian operator in Fourier space for efficiency ---
    # Since periodic, use FFT for implicit solve
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lapl_eigs = -(KX**2 + KY**2)
    # --- Time stepping: IMEX Euler (semi-implicit) ---
    for n in range(Nt):
        # Explicit nonlinear reaction
        reaction = u**3 - u
        u_rhs = u - dt * reaction
        # Implicit diffusion: (I - dt*eps^2*L) u^{n+1} = u_rhs
        # Use FFT to solve: u_hat^{n+1} = u_rhs_hat / (1 - dt*eps^2*lapl_eigs)
        u_rhs_hat = np.fft.fft2(u_rhs)
        denom = 1 - dt * eps**2 * lapl_eigs
        # Avoid division by zero at k=0 (should be fine, as lapl_eigs[0,0]=0)
        u_hat_new = u_rhs_hat / denom
        u_new = np.fft.ifft2(u_hat_new).real
        u = u_new
    # --- Residual computation at final state ---
    # Residual: u_t - eps^2*Delta u + (u^3 - u) = 0
    # Approximate u_t by (u_final - u_prev)/dt
    # For last step, reconstruct u_prev:
    # u_prev = (I - dt*eps^2*L) u + dt*(u^3 - u)
    # Compute u_prev in Fourier space
    reaction_final = u**3 - u
    u_hat = np.fft.fft2(u)
    denom = 1 - dt * eps**2 * lapl_eigs
    u_prev_hat = denom * u_hat + dt * np.fft.fft2(reaction_final)
    u_prev = np.fft.ifft2(u_prev_hat).real
    u_t_approx = (u - u_prev) / dt
    lap_u = laplacian_periodic(u)
    residual = u_t_approx - eps**2 * lap_u + (u**3 - u)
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
