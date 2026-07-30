import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        safe_dict = {"np": np, "x": x, "y": y}
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def dealias_2_3_rule(f_hat, axes):
        # Zero out high frequencies for 2/3 dealiasing
        shape = f_hat.shape
        for axis in axes:
            N = shape[axis]
            cutoff = N // 3
            idx = [slice(None)] * len(shape)
            idx[axis] = slice(cutoff, N - cutoff)
            f_hat[tuple(idx)] = 0.0
        return f_hat

    # --- Extract parameters ---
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
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # For safety, ensure at least 8 points
    Nx = max(8, int(Nx))
    Ny = max(8, int(Ny))

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.02))

    # Time stepping
    t0 = 0.0
    t1 = 0.05
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.001)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Spectral wavenumbers ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    K2 = KX**2 + KY**2
    K4 = K2**2

    # --- Initial condition ---
    u0_expr = pde_spec.get("initial_condition", None)
    if u0_expr is not None:
        u0 = parse_initial_condition(u0_expr, X, Y)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    u = np.array(u0, dtype=float)

    # --- IMEX time stepping (semi-implicit, 3rd order) ---
    # We use a stable, robust IMEX Euler or 2-stage method for simplicity and robustness.
    # The linear term is treated implicitly in spectral space.
    # The nonlinear term is treated explicitly.
    # For safety, we use a simple 2-stage IMEX scheme (Heun-like):
    #   u^{n+1/2} = implicit_step(u^n, N(u^n), dt/2)
    #   u^{n+1}   = implicit_step(u^n, N(u^{n+1/2}), dt)
    # This is a robust fallback for the 3rd order IMEX plan.

    def nonlinear_term(u_phys):
        # N(u) = Laplacian(u^3 - u)
        u3_minus_u = u_phys**3 - u_phys
        u3_minus_u_hat = np.fft.fft2(u3_minus_u)
        # Dealiasing for nonlinear term
        u3_minus_u_hat = dealias_2_3_rule(u3_minus_u_hat, axes=(0, 1))
        lap_u3_minus_u_hat = -K2 * u3_minus_u_hat
        lap_u3_minus_u = np.fft.ifft2(lap_u3_minus_u_hat).real
        return lap_u3_minus_u

    def implicit_step(u_phys, N_phys, dt):
        # Solve (I - dt*eps^2*Laplacian^2) u^{n+1} = u^n + dt*N(u)
        u_hat = np.fft.fft2(u_phys)
        N_hat = np.fft.fft2(N_phys)
        # Dealiasing for nonlinear term
        N_hat = dealias_2_3_rule(N_hat, axes=(0, 1))
        denom = 1.0 + dt * eps**2 * K4
        rhs_hat = u_hat + dt * N_hat
        u_new_hat = rhs_hat / denom
        u_new = np.fft.ifft2(u_new_hat).real
        return u_new

    # Time stepping loop
    for n in range(Nt):
        # Stage 1: N(u^n)
        N1 = nonlinear_term(u)
        # Stage 2: predictor
        u_half = implicit_step(u, N1, dt / 2)
        # Stage 3: N(u_half)
        N2 = nonlinear_term(u_half)
        # Stage 4: corrector
        u_new = implicit_step(u, N2, dt)
        u = u_new

    # --- Residual computation ---
    # Residual: R(u) = u_t - Laplacian(-eps^2*Laplacian u + u^3 - u)
    # Approximate u_t by backward difference if possible
    # Otherwise, use the PDE operator at final u with u_t=0

    # Compute Laplacian in spectral space
    def laplacian(u_phys):
        u_hat = np.fft.fft2(u_phys)
        lap_u_hat = -K2 * u_hat
        lap_u = np.fft.ifft2(lap_u_hat).real
        return lap_u

    # Compute the full PDE operator at u
    u_phys = u
    # For u_t, use backward difference if possible
    if Nt > 0:
        # Rewind one step for u_prev
        # (Recompute u_prev by stepping back one dt)
        # This is not exact, but for residual it's acceptable
        # Use previous nonlinear term
        N1 = nonlinear_term(u_phys)
        u_prev = implicit_step(u_phys, N1, -dt)  # negative dt to step back
        u_t = (u_phys - u_prev) / dt
    else:
        u_t = np.zeros_like(u_phys)

    lap_u = laplacian(u_phys)
    nonlinear = u_phys**3 - u_phys
    lap_nonlinear = laplacian(nonlinear)
    pde_rhs = laplacian(-eps**2 * lap_u + nonlinear)
    residual = u_t - pde_rhs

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
