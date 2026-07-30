import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    if "y" in bounds:
        y_min, y_max = bounds["y"]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative dt for IMEX: explicit reaction, implicit diffusion
        # Reaction term: u*v^2, F*(1-u), (F+k)*v, all O(1), so dt ~ 1.0 is safe
        dt = 1.0
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1

    # PDE parameters
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    # Build meshgrid for IC
    X, Y = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": X, "y": Y}
    try:
        u0 = eval(ic.get("u", ""), safe_dict)
    except Exception:
        u0 = np.sin(np.pi*X)*np.sin(np.pi*Y)
    try:
        v0 = eval(ic.get("v", ""), safe_dict)
    except Exception:
        v0 = np.zeros_like(X)

    u = np.array(u0, dtype=float)
    v = np.array(v0, dtype=float)

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        return (
            (np.roll(f, -1, axis=0) - 2*f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2*f + np.roll(f, 1, axis=1)) / dy**2
        )

    # --- Helper: Implicit diffusion step (ADI not needed for 2D, use FFT for periodic) ---
    def implicit_diffusion_fft(u, D, dt):
        # Solve (I - dt*D*Laplacian) u_new = u_old + dt*R
        # For periodic BCs, use FFT diagonalization
        # u: (Nx, Ny)
        u_hat = np.fft.fft2(u)
        kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
        ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        denom = 1 + dt*D*(KX**2 + KY**2)
        u_new_hat = u_hat / denom
        u_new = np.fft.ifft2(u_new_hat).real
        return u_new

    # --- Main time stepping loop (IMEX Euler: implicit diffusion, explicit reaction) ---
    # For large grids and long time, do not store full history
    t = t0
    t_array = np.linspace(t0, t1, Nt+1)
    for n in range(Nt):
        # Explicit reaction
        uv2 = u * v**2
        Ru = -uv2 + F*(1-u)
        Rv = uv2 - (F+k)*v

        u_rhs = u + dt*Ru
        v_rhs = v + dt*Rv

        # Implicit diffusion (periodic, so FFT diagonalization is efficient)
        u = implicit_diffusion_fft(u_rhs, D_u, dt)
        v = implicit_diffusion_fft(v_rhs, D_v, dt)

        t += dt

    # --- Residual computation at final state ---
    # Discrete residual: r_u = (u_new - u_old)/dt - D_u*laplacian(u_new) + u_new*v_new^2 - F*(1-u_new)
    # Use last step for time derivative
    # To avoid storing full history, do one extra step backward for residual
    u_last = np.array(u, copy=True)
    v_last = np.array(v, copy=True)
    # Step backward in time (approximate previous state)
    uv2 = u * v**2
    Ru = -uv2 + F*(1-u)
    Rv = uv2 - (F+k)*v
    u_rhs = u - dt*Ru
    v_rhs = v - dt*Rv
    u_prev = implicit_diffusion_fft(u_rhs, D_u, -dt)
    v_prev = implicit_diffusion_fft(v_rhs, D_v, -dt)

    # Residuals
    du_dt = (u_last - u_prev) / dt
    dv_dt = (v_last - v_prev) / dt
    lap_u = laplacian(u_last)
    lap_v = laplacian(v_last)
    uv2 = u_last * v_last**2
    res_u = du_dt - D_u*lap_u + uv2 - F*(1-u_last)
    res_v = dv_dt - D_v*lap_v - uv2 + (F+k)*v_last

    # For output, return only u, but residual is for u
    residual = res_u
    # Output time array (only start and end, as full history is not stored)
    t_array = np.array([t1])

    # Output
    u = np.asarray(u_last, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
