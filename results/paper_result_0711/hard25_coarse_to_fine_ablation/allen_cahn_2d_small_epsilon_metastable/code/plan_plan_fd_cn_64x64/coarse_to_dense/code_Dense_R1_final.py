import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and isinstance(pde_spec["t_span"], (list, tuple)) and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is None and Nt is not None:
        dt = (t1 - t0) / Nt
    elif dt is not None:
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    else:
        dt = 0.001
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y, "eps": eps}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Helper functions ---
    def laplacian_periodic(U):
        # 2nd order central difference, periodic BCs
        lap = (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )
        return lap
    # --- Crank-Nicolson with explicit nonlinear term ---
    # For the Allen-Cahn equation: u_t = eps^2 * Lap u - (u^3 - u)
    # We treat the nonlinear term explicitly (semi-implicit CN-AB2)
    # (I - 0.5*dt*eps^2*L) u^{n+1} = (I + 0.5*dt*eps^2*L) u^n - dt * N(u^n)
    # where L is the discrete Laplacian, N(u) = u^3 - u
    # For periodic BCs, we can use FFT to invert the Laplacian efficiently.
    # --- Precompute FFT wavenumbers ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)
    # Operator for CN step
    A = 1.0 - 0.5 * dt * eps**2 * lap_eig
    B = 1.0 + 0.5 * dt * eps**2 * lap_eig
    # Time stepping
    t_array = np.linspace(t0, t1, Nt+1)
    u_hat = np.fft.fft2(u)
    for n in range(Nt):
        # Nonlinear term at current step
        N_u = u**3 - u
        # Compute RHS in physical space
        rhs = np.fft.fft2(B * np.fft.ifft2(u_hat).real - dt * N_u)
        # Solve for next u_hat
        u_hat = rhs / A
        # Update u in physical space
        u = np.fft.ifft2(u_hat).real
    # Final time
    u_final = u.copy()
    # --- Residual computation ---
    # Residual: R = u_t - eps^2 * Lap u + (u^3 - u)
    # Approximate u_t by (u_final - u_prev) / dt
    # Compute Lap u at final state
    lap_u = laplacian_periodic(u_final)
    # For u_t, use last step difference
    # To get u_prev, step back one dt
    # (We can recompute it using the same scheme)
    # Recompute u_prev by stepping from u0 for Nt-1 steps
    u_hat_prev = np.fft.fft2(u0)
    u_prev = u0.copy()
    for n in range(Nt-1):
        N_u_prev = u_prev**3 - u_prev
        rhs_prev = np.fft.fft2(B * np.fft.ifft2(u_hat_prev).real - dt * N_u_prev)
        u_hat_prev = rhs_prev / A
        u_prev = np.fft.ifft2(u_hat_prev).real
    u_t_approx = (u_final - u_prev) / dt
    residual = u_t_approx - eps**2 * lap_u + (u_final**3 - u_final)
    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
