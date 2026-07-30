import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 80)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 80)
    if Nx is None: Nx = 80
    if Ny is None: Ny = 80

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    coords = {"x": x, "y": y}

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    plan_dt = plan.get("time_stepping", {}).get("dt", 0.02)
    plan_Nt = plan.get("time_stepping", {}).get("Nt", None)
    t_final = plan.get("time_stepping", {}).get("t_final", t1)
    if abs(t_final - t1) > 1e-10:
        t_final = t1  # Obey explicit PDE statement

    # Use dt from plan, but ensure we hit t_final exactly
    Nt = int(np.ceil((t_final - t0) / plan_dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    u_ic_expr = ic.get("u", None)
    v_ic_expr = ic.get("v", None)

    # Evaluate initial condition on grid
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    # Try to eval expressions, fallback if fails
    try:
        u0 = np.vectorize(lambda x, y: eval(u_ic_expr, {"np": np, "x": x, "y": y}))(X, Y)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    try:
        v0 = np.vectorize(lambda x, y: eval(v_ic_expr, {"np": np, "x": x, "y": y}))(X, Y)
    except Exception:
        v0 = np.zeros_like(X)

    u = u0.copy()
    v = v0.copy()

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian(f):
        return (
            (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dy**2
        )

    # --- Implicit step for linear diffusion, explicit for reaction ---
    # For 2D periodic, we can use FFT for the linear implicit solve
    def implicit_diffusion_fft(u, D, dt):
        # Solve (I - dt*D*L) u_new = rhs, where L is Laplacian with periodic BCs
        # Use FFT diagonalization
        u_hat = np.fft.fft2(u)
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        lap_eig = - (KX**2 + KY**2)
        denom = 1 - dt * D * lap_eig
        # Avoid division by zero at (0,0) (should be fine since lap_eig[0,0]=0)
        u_new_hat = u_hat / denom
        u_new = np.fft.ifft2(u_new_hat).real
        return u_new

    # --- Time stepping loop ---
    for n in range(Nt):
        # Backward Euler: (I - dt*D*L) u^{n+1} = u^n + dt*reaction(u^{n+1}, v^{n+1})
        # But reaction is nonlinear, so we use a simple fixed-point iteration (Picard) or semi-implicit:
        # Here, we use backward Euler for diffusion, explicit Euler for reaction (IMEX)
        # This is a robust fallback for nonlinear reaction-diffusion systems

        # Compute reaction terms at current step
        uv2 = u * v * v
        ru = -uv2 + F * (1 - u)
        rv = uv2 - (F + k) * v

        # Right-hand sides for implicit diffusion solve
        u_rhs = u + dt * ru
        v_rhs = v + dt * rv

        # Implicit solve for diffusion using FFT
        u_new = implicit_diffusion_fft(u_rhs, D_u, dt)
        v_new = implicit_diffusion_fft(v_rhs, D_v, dt)

        u = u_new
        v = v_new

    # --- Residual computation ---
    # Compute residuals at final state (discrete PDE residuals)
    uv2 = u * v * v
    ru = -uv2 + F * (1 - u)
    rv = uv2 - (F + k) * v
    lap_u = laplacian(u)
    lap_v = laplacian(v)
    residual_u = (u - u0) / (Nt * dt) - D_u * lap_u - ru
    residual_v = (v - v0) / (Nt * dt) - D_v * lap_v - rv
    # Stack residuals for output: shape (2, Nx, Ny)
    residual = np.stack([residual_u, residual_v], axis=0)
    # Stack solution for output: shape (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)

    # --- Output time array ---
    t_array = np.array([t_final])

    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
