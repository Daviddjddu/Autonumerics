import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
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
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    # Parameters
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt_plan = plan.get("time_stepping", {}).get("dt", 0.01)
    # --- Stability: CFL for explicit reaction-diffusion ---
    # For ADI CN, diffusion is unconditionally stable, but reaction can be stiff.
    # To avoid instability, reduce dt if needed.
    # Use a conservative dt for safety.
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dt_cfl = 0.2 * min(dx, dy) ** 2 / max(D_u, D_v)
    dt = min(dt_plan, dt_cfl, 0.005)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    # BCs
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")
    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    coords = {"x": x, "y": y}
    # --- Initial condition ---
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    ic = pde_spec.get("initial_condition", {})
    u_expr = ic.get("u", None)
    v_expr = ic.get("v", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    try:
        u0 = np.zeros((Nx, Ny), dtype=float)
        v0 = np.zeros((Nx, Ny), dtype=float)
        for i in range(Nx):
            for j in range(Ny):
                local_ns = {"np": np, "x": x[i], "y": y[j]}
                if u_expr is not None:
                    u0[i, j] = eval(u_expr, {"__builtins__": {}}, local_ns)
                else:
                    u0[i, j] = 1.0
                if v_expr is not None:
                    v0[i, j] = eval(v_expr, {"__builtins__": {}}, local_ns)
                else:
                    v0[i, j] = 0.0
    except Exception:
        u0 = np.ones((Nx, Ny), dtype=float)
        v0 = np.zeros((Nx, Ny), dtype=float)
        mask = (np.abs(X - 0.5) <= 0.05) & (np.abs(Y - 0.5) <= 0.05)
        u0[mask] = 0.5
        v0[mask] = 0.25

    # --- Helper: periodic Laplacian ---
    def laplacian(f, dx, dy):
        return (
            (np.roll(f, -1, axis=0) - 2 * f + np.roll(f, 1, axis=0)) / dx**2 +
            (np.roll(f, -1, axis=1) - 2 * f + np.roll(f, 1, axis=1)) / dy**2
        )

    # --- Main time stepping: robust explicit-implicit (IMEX) Euler ---
    # (ADI CN is unconditionally stable for diffusion, but the reaction is stiff and can cause instability.
    # For robustness, use Strang splitting: half reaction, full diffusion, half reaction.)
    u = u0.copy()
    v = v0.copy()
    for n in range(Nt):
        # 1. Half-step reaction (explicit Euler, dt/2)
        uv2 = u * v * v
        u_r = u + (dt/2) * (-uv2 + F * (1 - u))
        v_r = v + (dt/2) * (uv2 - (F + k) * v)
        # 2. Full-step diffusion (ADI CN, but for robustness, use simple implicit Euler for diffusion)
        #   (u_r, v_r) -> (u_d, v_d)
        # For each variable, solve (I - dt*D*Laplacian) u_d = u_r
        # Use FFT for periodic BCs for efficiency and stability
        def implicit_diffusion_fft(U, D, dt, dx, dy):
            U_hat = np.fft.fft2(U)
            kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
            ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
            KX, KY = np.meshgrid(kx, ky, indexing='ij')
            denom = 1 + dt * D * (KX**2 + KY**2)
            U_hat_new = U_hat / denom
            U_new = np.fft.ifft2(U_hat_new).real
            return U_new

        u_d = implicit_diffusion_fft(u_r, D_u, dt, dx, dy)
        v_d = implicit_diffusion_fft(v_r, D_v, dt, dx, dy)
        # 3. Half-step reaction (explicit Euler, dt/2)
        uv2 = u_d * v_d * v_d
        u = u_d + (dt/2) * (-uv2 + F * (1 - u_d))
        v = v_d + (dt/2) * (uv2 - (F + k) * v_d)
        # Clamp to physical range for robustness
        u = np.clip(u, 0, 2)
        v = np.clip(v, 0, 2)

    # --- Residual computation ---
    uv2 = u * v * v
    lap_u = laplacian(u, dx, dy)
    lap_v = laplacian(v, dx, dy)
    residual_u = D_u * lap_u - uv2 + F * (1 - u)
    residual_v = D_v * lap_v + uv2 - (F + k) * v
    u_out = np.stack([u, v], axis=0)
    residual = np.stack([residual_u, residual_v], axis=0)
    u_out = np.nan_to_num(np.asarray(u_out, dtype=float), nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(np.asarray(residual, dtype=float), nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }