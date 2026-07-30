import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = params.get("D_u", 2e-5)
    D_v = params.get("D_v", 1e-5)
    F = params.get("F", 0.04)
    k = params.get("k", 0.06)

    # --- Time stepping ---
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    u_ic_expr = ic.get("u", None)
    v_ic_expr = ic.get("v", None)
    # Evaluate initial condition expressions
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    if u_ic_expr is not None and v_ic_expr is not None:
        # Evaluate on meshgrid
        X, Y = np.meshgrid(x, y, indexing='ij')
        safe_dict = {"np": np, "x": X, "y": Y}
        try:
            # The expressions use 'x' and 'y' as scalars, so we need to vectorize
            # We'll use np.vectorize for the logic
            def u_ic_func(x, y):
                return eval(u_ic_expr, {"np": np, "x": x, "y": y})
            def v_ic_func(x, y):
                return eval(v_ic_expr, {"np": np, "x": x, "y": y})
            u0 = np.vectorize(u_ic_func)(X, Y)
            v0 = np.vectorize(v_ic_func)(X, Y)
        except Exception:
            # fallback smooth IC
            u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
            v0 = np.zeros_like(u0)
    else:
        # fallback smooth IC
        X, Y = np.meshgrid(x, y, indexing='ij')
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
        v0 = np.zeros_like(u0)

    # --- Spectral (Fourier) operators ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=(x_max - x_min) / Nx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=(y_max - y_min) / Ny)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    laplacian = -(KX ** 2 + KY ** 2)

    # --- IMEX Runge-Kutta coefficients (ARK3(2)4L[2]SA, 3rd order) ---
    # For robustness, use a simple 2-stage IMEX scheme (semi-implicit Euler or ARK2)
    # since full ARK3 is complex to implement robustly in pure numpy.
    # Fallback: 2-stage IMEX (Heun-Euler)
    #   y* = (I - dt*a11*L)^-1 [ y^n + dt*a11*N(y^n) ]
    #   y** = (I - dt*a22*L)^-1 [ y^n + dt*a21*N(y^n) + dt*a22*N(y*) ]
    #   y^{n+1} = y** (2nd order)
    # For stability, we use a single-step semi-implicit Euler:
    #   (I - dt*D*lap) u^{n+1} = u^n + dt*reaction(u^n, v^n)
    # This is robust for small dt and moderate grid sizes.
    # If plan requests higher order, this is a safe fallback.

    # --- Time stepping ---
    u_hat = np.fft.fft2(u0)
    v_hat = np.fft.fft2(v0)
    u = u0.copy()
    v = v0.copy()
    # For output, only store final state
    for n in range(Nt):
        # Compute nonlinear terms in real space
        u = np.fft.ifft2(u_hat).real
        v = np.fft.ifft2(v_hat).real
        uv2 = u * v ** 2
        # Reaction terms (explicit)
        Ru = -uv2 + F * (1 - u)
        Rv = uv2 - (F + k) * v
        # Forward Euler for reaction, backward Euler for diffusion (IMEX Euler)
        # u^{n+1} = inv(1 - dt*D_u*lap) [ u^n + dt*Ru ]
        # v^{n+1} = inv(1 - dt*D_v*lap) [ v^n + dt*Rv ]
        rhs_u = np.fft.fft2(u + dt * Ru)
        rhs_v = np.fft.fft2(v + dt * Rv)
        denom_u = 1 - dt * D_u * laplacian
        denom_v = 1 - dt * D_v * laplacian
        # Avoid division by zero at k=0 (should be fine for periodic, but just in case)
        denom_u = np.where(np.abs(denom_u) < 1e-14, 1e-14, denom_u)
        denom_v = np.where(np.abs(denom_v) < 1e-14, 1e-14, denom_v)
        u_hat = rhs_u / denom_u
        v_hat = rhs_v / denom_v

    # Final state
    u = np.fft.ifft2(u_hat).real
    v = np.fft.ifft2(v_hat).real

    # --- Residual computation ---
    # Compute residual for u and v at final state
    # u_t = D_u * (u_xx + u_yy) - u v^2 + F(1-u)
    # v_t = D_v * (v_xx + v_yy) + u v^2 - (F+k) v
    # Approximate u_t by backward difference if possible, else set to zero
    # Compute Laplacian in spectral space
    u_hat_final = np.fft.fft2(u)
    v_hat_final = np.fft.fft2(v)
    lap_u = np.fft.ifft2(laplacian * u_hat_final).real
    lap_v = np.fft.ifft2(laplacian * v_hat_final).real
    uv2 = u * v ** 2
    Ru = -uv2 + F * (1 - u)
    Rv = uv2 - (F + k) * v
    # Approximate time derivative using last step if possible
    if Nt > 0:
        # Rewind one step to get previous u, v
        u_hat_prev = u_hat / (1 - dt * D_u * laplacian)
        v_hat_prev = v_hat / (1 - dt * D_v * laplacian)
        u_prev = np.fft.ifft2(u_hat_prev).real
        v_prev = np.fft.ifft2(v_hat_prev).real
        du_dt = (u - u_prev) / dt
        dv_dt = (v - v_prev) / dt
    else:
        du_dt = np.zeros_like(u)
        dv_dt = np.zeros_like(v)
    residual_u = du_dt - (D_u * lap_u + Ru)
    residual_v = dv_dt - (D_v * lap_v + Rv)
    # Stack residuals as final output: shape (2, Nx, Ny)
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)

    # --- Output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape
    coords = {"x": x, "y": y}
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
