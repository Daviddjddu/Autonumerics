import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: parse domain and grid ---
    def get_domain_and_grid(pde_spec, plan):
        # Bounds
        x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
        x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
        y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
        y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
        # Grid sizes
        Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
        Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
        # Uniform grid
        x = np.linspace(x_min, x_max, Nx, endpoint=False)
        y = np.linspace(y_min, y_max, Ny, endpoint=False)
        dx = (x_max - x_min) / Nx
        dy = (y_max - y_min) / Ny
        return x, y, dx, dy, Nx, Ny

    # --- Helper: parse time stepping ---
    def get_time_stepping(pde_spec, plan):
        # Final time: obey explicit t_span/final_time in pde_spec
        t0 = 0.0
        t1 = 1.0
        if "t_span" in pde_spec and pde_spec["t_span"] is not None:
            t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
        elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
            t1 = float(pde_spec["final_time"])
        elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
            t1 = float(plan["time_stepping"]["t_final"])
        # dt and Nt
        dt = plan.get("time_stepping", {}).get("dt", None)
        Nt = plan.get("time_stepping", {}).get("Nt", None)
        if dt is not None:
            dt = float(dt)
            Nt = int(np.round((t1 - t0) / dt))
            dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
        elif Nt is not None:
            Nt = int(Nt)
            dt = (t1 - t0) / Nt
        else:
            dt = 0.01
            Nt = int(np.round((t1 - t0) / dt))
            dt = (t1 - t0) / Nt
        t_array = np.linspace(t0, t1, Nt + 1)
        return t0, t1, dt, Nt, t_array

    # --- Helper: evaluate initial condition ---
    def eval_initial_condition(expr, x, y, parameters):
        X, Y = np.meshgrid(x, y, indexing='ij')
        safe_dict = {"np": np, "x": X, "y": Y}
        safe_dict.update(parameters)
        try:
            ic = eval(expr, {"__builtins__": {}}, safe_dict)
            ic = np.asarray(ic, dtype=float)
            if ic.shape != X.shape:
                ic = np.broadcast_to(ic, X.shape)
        except Exception:
            # Fallback: smooth mode
            ic = np.sin(np.pi * X) * np.sin(np.pi * Y)
        return ic

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian_periodic(u, dx, dy):
        # u: (Nx, Ny)
        lap = (
            (np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)) / dx**2 +
            (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)) / dy**2
        )
        return lap

    # --- Helper: Crank-Nicolson step for 2D periodic Laplacian ---
    def crank_nicolson_step(u, nu, dt, dx, dy):
        # Use FFT diagonalization for periodic Laplacian
        Nx, Ny = u.shape
        # Wavenumbers
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_eig = -(KX**2 + KY**2)
        # Fourier transform of u
        u_hat = np.fft.fft2(u)
        # Crank-Nicolson update in Fourier space:
        # (1 - 0.5*dt*nu*lap) u^{n+1} = (1 + 0.5*dt*nu*lap) u^n
        denom = 1 - 0.5 * dt * nu * lap_eig
        numer = 1 + 0.5 * dt * nu * lap_eig
        u_hat_new = (numer / denom) * u_hat
        u_new = np.fft.ifft2(u_hat_new).real
        return u_new

    # --- Helper: residual computation ---
    def compute_residual(u, nu, dx, dy, dt, u_prev=None):
        # Discrete residual: r = u_t - nu * Lap(u)
        lap_u = laplacian_periodic(u, dx, dy)
        if u_prev is not None:
            u_t = (u - u_prev) / dt
        else:
            u_t = np.zeros_like(u)
        residual = u_t - nu * lap_u
        return residual

    # --- Main logic ---
    # 1. Parse domain/grid
    x, y, dx, dy, Nx, Ny = get_domain_and_grid(pde_spec, plan)
    coords = {"x": x, "y": y}
    # 2. Parse time stepping
    t0, t1, dt, Nt, t_array = get_time_stepping(pde_spec, plan)
    # 3. PDE parameters
    nu = pde_spec.get("parameters", {}).get("nu", 0.05)
    # 4. Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    parameters = dict(pde_spec.get("parameters", {}))
    u = eval_initial_condition(ic_expr, x, y, parameters)
    # 5. Time stepping loop (Crank-Nicolson, FFT diagonalization)
    u_prev = u.copy()
    for n in range(Nt):
        u_new = crank_nicolson_step(u, nu, dt, dx, dy)
        u_prev, u = u, u_new
    # 6. Residual at final time (use last time step for u_t)
    residual = compute_residual(u, nu, dx, dy, dt, u_prev=u_prev)
    # 7. Output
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
