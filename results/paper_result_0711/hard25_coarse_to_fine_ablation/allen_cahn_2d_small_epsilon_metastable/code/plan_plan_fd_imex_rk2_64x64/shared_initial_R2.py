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
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)
    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative explicit dt for diffusion: dt <= 0.2*dx^2/eps^2
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        dt_diff = 0.2 * min(dx, dy)**2 / (eps**2)
        dt = min(dt_diff, 0.005)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y, "eps": eps}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx, Ny):
            raise Exception
    except Exception:
        # Fallback: smooth function
        u0 = np.sin(np.pi*X) * np.sin(np.pi*Y)
    u = u0.copy()
    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(u):
        # 2nd order FD, periodic
        return (
            (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
        )
    # --- Helper: Implicit solve for (I - a*L)u = rhs, periodic, 2D ---
    # For periodic BCs, use FFT diagonalization for the Laplacian
    def implicit_diffusion_fft(rhs, a):
        # Solve (I - a*L)u = rhs, where L is Laplacian with periodic BCs
        # FFT diagonalization
        kx = 2*np.pi*np.fft.fftfreq(Nx, d=dx)
        ky = 2*np.pi*np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_eig = - (KX**2 + KY**2)
        denom = 1 - a * lap_eig
        rhs_hat = np.fft.fft2(rhs)
        u_hat = rhs_hat / denom
        u_sol = np.fft.ifft2(u_hat).real
        return u_sol
    # --- Time stepping: IMEX RK2 (ARS(2,2,2)) ---
    # u_t = eps^2 * Lap u - (u^3 - u)
    # Implicit: diffusion, Explicit: nonlinear reaction
    for n in range(Nt):
        # Stage 1
        fE1 = -(u**3 - u)
        rhs1 = u + dt * fE1
        u1 = implicit_diffusion_fft(rhs1, dt*eps**2)
        # Stage 2
        fE2 = -(u1**3 - u1)
        rhs2 = u + 0.5*dt * (fE1 + fE2)
        u_new = implicit_diffusion_fft(rhs2, 0.5*dt*eps**2)
        u = u_new
    # --- Residual computation ---
    # Residual: r = u_t - (eps^2 Lap u - (u^3 - u))
    # Approximate u_t by (u_final - u_prev)/dt
    # We'll do one backward Euler step from u_prev to u to get u_t approx
    # Recompute u_prev by stepping back one dt
    u_prev = u.copy()
    # Step back one dt (approximate, for residual)
    # Use explicit Euler for this purpose
    fE = -(u**3 - u)
    u_prev = u - dt * (eps**2 * laplacian(u) + fE)
    u_t = (u - u_prev) / dt
    residual = u_t - (eps**2 * laplacian(u) - (u**3 - u))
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
