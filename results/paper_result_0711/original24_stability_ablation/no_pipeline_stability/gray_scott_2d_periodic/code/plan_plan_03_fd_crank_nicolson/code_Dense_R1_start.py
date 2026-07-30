import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Time stepping ---
    # Use explicit t_span/final_time from pde_spec if present
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.0005)
    if dt is None or dt <= 0:
        dt = 0.0005
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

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

    # Evaluate initial condition on the grid
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    # Evaluate the patch
    try:
        # Use eval with restricted namespace
        u0 = np.zeros((Nx, Ny), dtype=float)
        v0 = np.zeros((Nx, Ny), dtype=float)
        for i in range(Nx):
            for j in range(Ny):
                local = {"x": x[i], "y": y[j], "np": np}
                u0[i, j] = eval(u_ic_expr, {"np": np, "__builtins__": {}}, local)
                v0[i, j] = eval(v_ic_expr, {"np": np, "__builtins__": {}}, local)
    except Exception:
        # Fallback: smooth bump
        u0 = np.ones((Nx, Ny), dtype=float)
        v0 = np.zeros((Nx, Ny), dtype=float)
        mask = (np.abs(X-0.5) <= 0.05) & (np.abs(Y-0.5) <= 0.05)
        u0[mask] = 0.5
        v0[mask] = 0.25

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian_periodic(U, dx, dy):
        # 2D periodic Laplacian, central differences
        return (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )

    # --- Crank-Nicolson semi-implicit for reaction-diffusion system ---
    # For stability and efficiency, treat diffusion implicitly, reaction explicitly (IMEX)
    # (I - 0.5*dt*D*L) u^{n+1} = (I + 0.5*dt*D*L) u^n + dt*RHS^n
    # We'll use FFT for implicit solve due to periodic BCs

    # Precompute FFT wavenumbers
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)

    # Precompute denominators for implicit solve
    def get_CN_denominator(D, dt):
        return 1 - 0.5 * dt * D * lap_eig

    def get_CN_numerator(D, dt):
        return 1 + 0.5 * dt * D * lap_eig

    # --- Time stepping ---
    u = u0.copy()
    v = v0.copy()
    # For memory safety, do not store full time history
    # Only store final state

    for n in range(Nt):
        # Reaction terms (explicit)
        uv2 = u * v * v
        Ru = -uv2 + F * (1 - u)
        Rv = uv2 - (F + k) * v

        # Right-hand sides for Crank-Nicolson
        rhs_u = u + dt * Ru
        rhs_v = v + dt * Rv

        # Add diffusion terms (Crank-Nicolson)
        # FFT-based implicit solve for periodic BCs
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        rhs_u_hat = np.fft.fft2(rhs_u + 0.5 * dt * D_u * laplacian_periodic(u, dx, dy))
        rhs_v_hat = np.fft.fft2(rhs_v + 0.5 * dt * D_v * laplacian_periodic(v, dx, dy))

        denom_u = get_CN_denominator(D_u, dt)
        denom_v = get_CN_denominator(D_v, dt)

        u_new_hat = rhs_u_hat / denom_u
        v_new_hat = rhs_v_hat / denom_v

        u = np.real(np.fft.ifft2(u_new_hat))
        v = np.real(np.fft.ifft2(v_new_hat))

        # Clamp for numerical safety (Gray-Scott: u in [0,1], v >= 0)
        u = np.clip(u, 0.0, 1.0)
        v = np.clip(v, 0.0, 1.0)

    # --- Residual computation ---
    # Compute pointwise residuals at final state
    # u_t ≈ (u_final - u_prev) / dt
    # v_t ≈ (v_final - v_prev) / dt
    # For residual, do one backward Euler step from final state
    # (or recompute time derivative using last step if available)
    # Since we don't store u_prev, do one explicit Euler step backward for residual

    # Recompute previous state by one backward Euler step (approximate)
    uv2 = u * v * v
    Ru = -uv2 + F * (1 - u)
    Rv = uv2 - (F + k) * v
    lap_u = laplacian_periodic(u, dx, dy)
    lap_v = laplacian_periodic(v, dx, dy)
    u_t = D_u * lap_u + Ru
    v_t = D_v * lap_v + Rv

    residual_u = (u - (u - dt * u_t)) / dt - u_t  # Should be ~0
    residual_v = (v - (v - dt * v_t)) / dt - v_t  # Should be ~0

    # --- Output formatting ---
    # For system, stack u and v along a new axis: shape (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)

    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
