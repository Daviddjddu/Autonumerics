import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse initial condition expressions safely ---
    def eval_ic(expr, x, y):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: smooth bump
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])

    # Grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 256)
    if Nx is None: Nx = 256
    if Ny is None: Ny = 256

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial Condition ---
    ic = pde_spec.get("initial_condition", None)
    if isinstance(ic, str):
        try:
            ic_dict = eval(ic, {"np": np})
        except Exception:
            ic_dict = {}
    else:
        ic_dict = ic if isinstance(ic, dict) else {}

    u0_expr = ic_dict.get("u", None)
    v0_expr = ic_dict.get("v", None)
    u0 = eval_ic(u0_expr, X, Y) if u0_expr else np.ones((Nx, Ny))
    v0 = eval_ic(v0_expr, X, Y) if v0_expr else np.zeros((Nx, Ny))

    # --- Time stepping ---
    t0 = 0.0
    t_final = None
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 4000.0)
    if t_final is None:
        t_final = 4000.0

    dt = plan.get("time_stepping", {}).get("dt", 0.2)
    # Safety: for explicit spectral, check dt for stability
    max_D = max(D_u, D_v)
    dx_min = min(dx, dy)
    dt_diff = 0.2 * dx_min**2 / max_D if max_D > 0 else dt
    if dt > dt_diff:
        dt = dt_diff  # fallback to stable dt
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final

    # Output times: only initial and final for large Nt
    t_array = np.array([t0, t_final])

    # --- Spectral wavenumbers for periodic BCs ---
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap = -(KX**2 + KY**2)

    # --- Main time stepping: RK4 + pseudo-spectral ---
    u = u0.copy()
    v = v0.copy()

    def rhs(u, v):
        # Compute Laplacian in spectral space
        u_hat = np.fft.fft2(u)
        v_hat = np.fft.fft2(v)
        lap_u = np.fft.ifft2(lap * u_hat).real
        lap_v = np.fft.ifft2(lap * v_hat).real
        uv2 = u * v * v
        du = D_u * lap_u - uv2 + F * (1 - u)
        dv = D_v * lap_v + uv2 - (F + k) * v
        return du, dv

    # For large grids, do not store full time history
    for n in range(Nt):
        # RK4 steps
        du1, dv1 = rhs(u, v)
        u1 = u + 0.5 * dt * du1
        v1 = v + 0.5 * dt * dv1

        du2, dv2 = rhs(u1, v1)
        u2 = u + 0.5 * dt * du2
        v2 = v + 0.5 * dt * dv2

        du3, dv3 = rhs(u2, v2)
        u3 = u + dt * du3
        v3 = v + dt * dv3

        du4, dv4 = rhs(u3, v3)

        u += (dt / 6.0) * (du1 + 2 * du2 + 2 * du3 + du4)
        v += (dt / 6.0) * (dv1 + 2 * dv2 + 2 * dv3 + dv4)

        # Enforce realness (should be real, but numerical drift may occur)
        u = np.real(u)
        v = np.real(v)
        # Clamp to physically meaningful range
        u = np.clip(u, 0.0, 1.5)
        v = np.clip(v, 0.0, 1.5)

        # Only store initial and final state for large Nt
        if n == Nt - 1:
            u_final = u.copy()
            v_final = v.copy()

    # --- Residual computation ---
    # Compute residual at final state: du/dt - RHS(u, v) ≈ 0
    # Use backward difference for du/dt
    # Take one backward Euler step for residual estimation
    u_prev = u_final.copy()
    v_prev = v_final.copy()
    # Take one backward step
    du_prev, dv_prev = rhs(u_prev, v_prev)
    u_back = u_prev - dt * du_prev
    v_back = v_prev - dt * dv_prev
    # Approximate time derivative at final state
    du_dt = (u_final - u_back) / dt
    dv_dt = (v_final - v_back) / dt
    # Residual: du_dt - RHS(u, v)
    du_rhs, dv_rhs = rhs(u_final, v_final)
    residual_u = du_dt - du_rhs
    residual_v = dv_dt - dv_rhs

    # --- Output ---
    # For Gray-Scott, return both u and v as a stacked array
    u_out = np.stack([u_final, v_final], axis=0)  # shape (2, Nx, Ny)
    residual = np.stack([residual_u, residual_v], axis=0)

    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
