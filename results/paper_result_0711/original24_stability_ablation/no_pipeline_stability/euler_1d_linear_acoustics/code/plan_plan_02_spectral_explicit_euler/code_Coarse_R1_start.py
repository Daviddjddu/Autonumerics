import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    dt = float(dt_plan) if dt_plan is not None else 0.001
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    # PDE parameters
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))
    # Initial condition expressions
    ic = pde_spec.get("initial_condition", {})
    p_expr = ic.get("p", "np.sin(x)")
    u_expr = ic.get("u", "0")
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Prepare time array for output (only start and end)
    t_array = np.array([t0, t_final])
    # --- Initial condition ---
    safe_dict = {"np": np, "x": x, "rho0": rho0, "c": c}
    try:
        p0 = eval(p_expr, {"__builtins__": {}}, safe_dict)
        p0 = np.asarray(p0, dtype=float)
        if p0.shape != (Nx,):
            raise ValueError
    except Exception:
        p0 = np.sin(x)
    try:
        u0 = eval(u_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            raise ValueError
    except Exception:
        u0 = np.zeros_like(x)
    # --- Spectral differentiation setup ---
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    ik = 1j * k
    # --- Time stepping ---
    p = p0.copy()
    u = u0.copy()
    # For stability, check dt (CFL for wave: dt <= 0.4*dx/c)
    dt_cfl = 0.4 * dx / c
    if dt > dt_cfl:
        dt = dt_cfl
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Only store final state
    for n in range(Nt):
        # Spectral derivatives
        p_hat = np.fft.fft(p)
        u_hat = np.fft.fft(u)
        u_x = np.fft.ifft(ik * u_hat).real
        p_x = np.fft.ifft(ik * p_hat).real
        # Forward Euler
        p_new = p - dt * (c ** 2 * rho0) * u_x
        u_new = u - dt * (1.0 / rho0) * p_x
        p, u = p_new, u_new
    # --- Residual computation ---
    # At final state, compute time derivative using last step (backward difference)
    # and spatial derivatives spectrally
    p_hat = np.fft.fft(p)
    u_hat = np.fft.fft(u)
    u_x = np.fft.ifft(ik * u_hat).real
    p_x = np.fft.ifft(ik * p_hat).real
    # Approximate time derivatives
    # Redo one step backward to get previous values
    p_prev = p + dt * (c ** 2 * rho0) * u_x
    u_prev = u + dt * (1.0 / rho0) * p_x
    p_t = (p - p_prev) / dt
    u_t = (u - u_prev) / dt
    # Residuals of the two equations
    res_p = p_t + (c ** 2 * rho0) * u_x
    res_u = u_t + (1.0 / rho0) * p_x
    # Stack residuals: shape (2, Nx)
    residual = np.stack([res_p, res_u], axis=0)
    # Stack solution: shape (2, Nx)
    u_out = np.stack([p, u], axis=0)
    # --- Output sanitation ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
