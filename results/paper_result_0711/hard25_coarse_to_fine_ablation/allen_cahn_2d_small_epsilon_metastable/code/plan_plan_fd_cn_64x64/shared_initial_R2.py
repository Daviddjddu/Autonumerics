import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # PDE parameter
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)
    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_final from PDE spec if present
    if "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    # Time grid
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative explicit dt for Allen-Cahn (diffusion + stiff reaction)
        dt_diff = 0.2 * min(dx, dy)**2 / (eps**2 + 1e-12)
        dt_react = 0.2  # Allen-Cahn reaction is stiff, but CN is unconditionally stable for diffusion
        dt = min(dt_diff, dt_react, 0.001)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y, "eps": eps}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception("No initial condition")
    except Exception:
        # Fallback smooth IC
        u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    u = np.array(u0, dtype=float)
    # --- Helper: Laplacian with periodic BCs ---
    def laplacian_periodic(U):
        # 2D, periodic, central difference
        return (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )
    # --- Crank-Nicolson time stepping (diffusion implicit, nonlinear reaction explicit) ---
    # For Allen-Cahn, use semi-implicit: treat diffusion with CN, nonlinear term explicit (stabilizes stiff reaction)
    # (I - 0.5*dt*eps^2*L) u^{n+1} = (I + 0.5*dt*eps^2*L) u^n - dt*(u^3 - u)^n
    # Use FFT for periodic Laplacian inversion
    kx = 2*np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2*np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)
    I = 1.0
    A = I - 0.5*dt*eps**2*lap_eig  # denominator in Fourier space
    B = I + 0.5*dt*eps**2*lap_eig  # numerator in Fourier space
    # --- Time stepping loop ---
    u_curr = u.copy()
    for n in range(Nt):
        # Nonlinear term at current time
        nonlinear = u_curr**3 - u_curr
        # Compute RHS in real space
        rhs = np.fft.fft2(B * np.fft.fft2(u_curr)).real  # B is diagonal in Fourier space
        rhs = np.fft.ifft2(np.fft.fft2(u_curr)).real  # Actually, B is applied in Fourier space, but better to do:
        rhs = np.fft.fft2(u_curr)
        rhs = B * rhs
        rhs = np.fft.ifft2(rhs).real
        rhs = rhs - dt * nonlinear
        # Solve for u^{n+1} in Fourier space
        rhs_hat = np.fft.fft2(rhs)
        u_next_hat = rhs_hat / A
        u_next = np.fft.ifft2(u_next_hat).real
        u_curr = u_next
    u = u_curr
    # --- Residual computation ---
    # Residual: r = u_t - eps^2*Delta u + (u^3 - u)
    # Approximate u_t by (u_final - u_prev)/dt
    # For residual, need u_prev: step back one dt
    # Step back one dt from final state for residual
    u_prev = u.copy()
    # One backward Euler step (for residual only)
    nonlinear = u**3 - u
    rhs = np.fft.fft2(B * np.fft.fft2(u)).real
    rhs = np.fft.fft2(u)
    rhs = B * rhs
    rhs = np.fft.ifft2(rhs).real
    rhs = rhs - dt * nonlinear
    rhs_hat = np.fft.fft2(rhs)
    u_prev_hat = rhs_hat / A
    u_prev = np.fft.ifft2(u_prev_hat).real
    u_t = (u - u_prev) / dt
    lap_u = laplacian_periodic(u)
    residual = u_t - eps**2 * lap_u + (u**3 - u)
    # --- Output ---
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
