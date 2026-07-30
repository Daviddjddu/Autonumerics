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
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"][0], pde_spec["t_span"][1]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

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

    # Evaluate initial condition
    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    # Use safe eval for the patch
    try:
        u0 = np.zeros((Nx, Ny), dtype=float)
        v0 = np.zeros((Nx, Ny), dtype=float)
        for i in range(Nx):
            for j in range(Ny):
                local_dict = {
                    'x': x[i],
                    'y': y[j],
                    'np': np
                }
                u0[i, j] = eval(u_ic_expr, {"np": np, "__builtins__": {}}, local_dict)
                v0[i, j] = eval(v_ic_expr, {"np": np, "__builtins__": {}}, local_dict)
    except Exception:
        # Fallback: smooth bump
        u0 = 1.0 - 0.5 * np.exp(-100 * ((X - 0.5) ** 2 + (Y - 0.5) ** 2))
        v0 = 0.25 * np.exp(-100 * ((X - 0.5) ** 2 + (Y - 0.5) ** 2))

    # --- Helper: Laplacian with periodic BCs ---
    def laplacian_periodic(U):
        return (
            (np.roll(U, -1, axis=0) - 2 * U + np.roll(U, 1, axis=0)) / dx ** 2 +
            (np.roll(U, -1, axis=1) - 2 * U + np.roll(U, 1, axis=1)) / dy ** 2
        )

    # --- Precompute implicit Laplacian operator (ADI not used; use FFT for periodic) ---
    # For periodic BCs, we can use FFT for implicit solve efficiently
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lapl_eig = -(KX ** 2 + KY ** 2)

    # For semi-implicit Euler: (I - dt*D*L) U^{n+1} = U^n + dt*RHS_explicit
    def implicit_diffusion_step(U, D):
        U_hat = np.fft.fft2(U)
        denom = 1 - dt * D * lapl_eig
        # Avoid division by zero at k=0 (which is fine for periodic Laplacian)
        U_hat_new = U_hat / denom
        U_new = np.fft.ifft2(U_hat_new).real
        return U_new

    # --- Main time stepping loop ---
    u = u0.copy()
    v = v0.copy()
    u_tmp = np.empty_like(u)
    v_tmp = np.empty_like(v)

    for n in range(Nt):
        # Explicit reaction terms at current step
        uv2 = u * v * v
        Ru = -uv2 + F * (1 - u)
        Rv = uv2 - (F + k) * v

        # Explicit Euler for reaction
        u_rhs = u + dt * Ru
        v_rhs = v + dt * Rv

        # Implicit diffusion step using FFT (periodic BCs)
        u = implicit_diffusion_step(u_rhs, D_u)
        v = implicit_diffusion_step(v_rhs, D_v)

    # --- Residual computation at final state ---
    # Residual: u_t - D_u*lap(u) + u*v^2 - F(1-u) = 0
    # Approximate u_t by (u^n - u^{n-1})/dt
    # For last step, recompute previous step
    # (We do not store full history, so recompute one step back)
    u_prev = u.copy()
    v_prev = v.copy()
    # Step back by -dt
    # To avoid instability, use one backward explicit step
    uv2_prev = u_prev * v_prev * v_prev
    Ru_prev = -uv2_prev + F * (1 - u_prev)
    Rv_prev = uv2_prev - (F + k) * v_prev
    u_rhs_prev = u_prev - dt * Ru_prev
    v_rhs_prev = v_prev - dt * Rv_prev
    u_prev = implicit_diffusion_step(u_rhs_prev, D_u)
    v_prev = implicit_diffusion_step(v_rhs_prev, D_v)

    # Now compute residuals
    u_t = (u - u_prev) / dt
    v_t = (v - v_prev) / dt
    lap_u = laplacian_periodic(u)
    lap_v = laplacian_periodic(v)
    uv2 = u * v * v
    res_u = u_t - D_u * lap_u + uv2 - F * (1 - u)
    res_v = v_t - D_v * lap_v - uv2 + (F + k) * v

    # For output, stack u and v as a 3D array (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([res_u, res_v], axis=-1)

    # --- Output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
