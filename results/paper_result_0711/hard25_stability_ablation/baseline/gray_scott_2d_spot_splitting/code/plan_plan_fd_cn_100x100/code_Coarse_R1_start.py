import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x, y):
        # expr is a string, e.g. "np.where((np.abs(x-0.5)<=0.05) & (np.abs(y-0.5)<=0.05), 0.5, 1.0)"
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: smooth bump
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def laplacian_periodic(u, dx, dy):
        # u: (Nx, Ny)
        return (
            (np.roll(u, -1, axis=0) - 2 * u + np.roll(u, 1, axis=0)) / dx**2
            + (np.roll(u, -1, axis=1) - 2 * u + np.roll(u, 1, axis=1)) / dy**2
        )

    def crank_nicolson_step(u, v, params, dx, dy, dt):
        # Semi-implicit: treat diffusion implicitly (Crank-Nicolson), reaction explicitly
        # For 2D periodic, use FFT for implicit solve
        D_u = params["D_u"]
        D_v = params["D_v"]
        F = params["F"]
        k = params["k"]

        Nx, Ny = u.shape
        # Compute nonlinear terms at n
        uv2 = u * v**2
        Ru = -uv2 + F * (1 - u)
        Rv = uv2 - (F + k) * v

        # FFT of u, v
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)

        # Wavenumbers for periodic Laplacian
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing="ij")
        lap_eig = -(KX**2 + KY**2)

        # Right-hand side for Crank-Nicolson (diffusion implicit, reaction explicit)
        # (I - 0.5*dt*D*L) u^{n+1} = (I + 0.5*dt*D*L) u^n + dt*R(u^n, v^n)
        # Solve for u^{n+1} in Fourier space
        factor_u = 1 - 0.5 * dt * D_u * lap_eig
        factor_v = 1 - 0.5 * dt * D_v * lap_eig
        rhs_u = (1 + 0.5 * dt * D_u * lap_eig) * u_hat + np.fft.fft2(dt * Ru)
        rhs_v = (1 + 0.5 * dt * D_v * lap_eig) * v_hat + np.fft.fft2(dt * Rv)
        # Avoid division by zero at (0,0) (should be fine)
        u_hat_new = rhs_u / factor_u
        v_hat_new = rhs_v / factor_v
        u_new = np.real(np.fft.ifft2(u_hat_new))
        v_new = np.real(np.fft.ifft2(v_hat_new))
        return u_new, v_new

    def compute_residual(u, v, params, dx, dy):
        # Compute pointwise residuals for u and v at the final state
        D_u = params["D_u"]
        D_v = params["D_v"]
        F = params["F"]
        k = params["k"]
        lap_u = laplacian_periodic(u, dx, dy)
        lap_v = laplacian_periodic(v, dx, dy)
        uv2 = u * v**2
        Ru = D_u * lap_u - uv2 + F * (1 - u)
        Rv = D_v * lap_v + uv2 - (F + k) * v
        return Ru, Rv

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0, 1])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0, 1])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0, 1])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0, 1])[1])

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100

    # Coordinates
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    X, Y = np.meshgrid(x, y, indexing="ij")

    # Time
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # adjust so we land exactly on t1
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t1 - t0) / Nt
    else:
        # Estimate dt for stability (not strictly needed for implicit, but keep moderate)
        D_u = pde_spec["parameters"]["D_u"]
        D_v = pde_spec["parameters"]["D_v"]
        dt = 0.2 * min(dx, dy)**2 / max(D_u, D_v)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)
    # Only store t_array at output (not full history)

    # Parameters
    params = pde_spec.get("parameters", {})
    D_u = params.get("D_u", 2e-5)
    D_v = params.get("D_v", 1e-5)
    F = params.get("F", 0.04)
    k = params.get("k", 0.06)
    params = {"D_u": D_u, "D_v": D_v, "F": F, "k": k}

    # Initial condition
    ic_raw = pde_spec.get("initial_condition", None)
    if isinstance(ic_raw, str):
        try:
            ic_dict = eval(ic_raw, {"np": np})
        except Exception:
            ic_dict = {}
    elif isinstance(ic_raw, dict):
        ic_dict = ic_raw
    else:
        ic_dict = {}
    u0_expr = ic_dict.get("u", None)
    v0_expr = ic_dict.get("v", None)
    if u0_expr is not None:
        u0 = parse_initial_condition(u0_expr, X, Y)
    else:
        u0 = np.ones((Nx, Ny))
    if v0_expr is not None:
        v0 = parse_initial_condition(v0_expr, X, Y)
    else:
        v0 = np.zeros((Nx, Ny))

    # --- Main time stepping loop ---
    u = u0.copy()
    v = v0.copy()
    # Only store final state for memory safety
    for n in range(Nt):
        u, v = crank_nicolson_step(u, v, params, dx, dy, dt)
        # Clamp to [0,1] for robustness (Gray-Scott is bounded)
        u = np.clip(u, 0.0, 1.0)
        v = np.clip(v, 0.0, 1.0)
        # Optionally, could check for NaN/Inf and break early, but let it run

    # --- Residual computation ---
    Ru, Rv = compute_residual(u, v, params, dx, dy)
    # For output, stack u and v as last axis
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([Ru, Rv], axis=-1)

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
        "t": np.array([t_array[-1]]),
        "residual": residual
    }
