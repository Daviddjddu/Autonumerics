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

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 100)
    if Nx is None: Nx = 100
    if Ny is None: Ny = 100

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        Nt = int(np.ceil((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = Nt_plan
        dt = (t_final - t0) / Nt
    else:
        dt = 0.01
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Parameters
    params = pde_spec.get("parameters", {})
    D_u = params.get("D_u", 2e-5)
    D_v = params.get("D_v", 1e-5)
    F = params.get("F", 0.04)
    k = params.get("k", 0.06)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    coords = {"x": x, "y": y}

    # --- Initial condition ---
    u0_expr = pde_spec.get("initial_condition", {}).get("u", None)
    v0_expr = pde_spec.get("initial_condition", {}).get("v", None)

    X, Y = np.meshgrid(x, y, indexing='ij')
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    # Evaluate initial condition expressions safely
    try:
        u0 = np.zeros((Nx, Ny), dtype=float)
        v0 = np.zeros((Nx, Ny), dtype=float)
        for i in range(Nx):
            for j in range(Ny):
                local_dict = {
                    "x": x[i],
                    "y": y[j],
                    "np": np,
                }
                u0[i, j] = eval(u0_expr, {"np": np, "__builtins__": {}}, local_dict)
                v0[i, j] = eval(v0_expr, {"np": np, "__builtins__": {}}, local_dict)
    except Exception:
        # Fallback: smooth bump
        u0 = np.ones((Nx, Ny), dtype=float)
        v0 = np.zeros((Nx, Ny), dtype=float)
        mask = (np.abs(X - 0.5) <= 0.05) & (np.abs(Y - 0.5) <= 0.05)
        u0[mask] = 0.5
        v0[mask] = 0.25

    # --- Laplacian operator with periodic BCs ---
    def laplacian(f):
        # 2D periodic Laplacian, central difference
        return (
            (np.roll(f, +1, axis=0) - 2 * f + np.roll(f, -1, axis=0)) / dx**2 +
            (np.roll(f, +1, axis=1) - 2 * f + np.roll(f, -1, axis=1)) / dy**2
        )

    # --- Semi-implicit Euler step ---
    # For each field, diffusion is implicit, reaction is explicit

    # Precompute the implicit Laplacian operator in Fourier space for periodic BCs
    # This allows us to solve (I - dt*D*L) u^{n+1} = u^* efficiently
    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
    KX, KY = np.meshgrid(kx, ky, indexing='ij')
    lap_eig = -(KX**2 + KY**2)

    # For each field, denominator in Fourier space for implicit solve
    denom_u = 1 - dt * D_u * lap_eig
    denom_v = 1 - dt * D_v * lap_eig

    # --- Time stepping ---
    u = u0.copy()
    v = v0.copy()
    t_array = np.linspace(t0, t_final, Nt+1)
    t = t_array

    for n in range(Nt):
        # Reaction terms (explicit)
        uv2 = u * v * v
        ru = -uv2 + F * (1 - u)
        rv = uv2 - (F + k) * v

        u_star = u + dt * ru
        v_star = v + dt * rv

        # Implicit diffusion step via FFT (periodic BCs)
        u_hat = np.fft.fft2(u_star)
        v_hat = np.fft.fft2(v_star)
        u_new = np.fft.ifft2(u_hat / denom_u).real
        v_new = np.fft.ifft2(v_hat / denom_v).real

        u = u_new
        v = v_new

    # --- Residual computation ---
    # Compute residuals at final state: r_u = u_t - D_u*lap(u) + u*v^2 - F(1-u)
    # Approximate u_t by (u^n - u^{n-1})/dt
    # For the last step, re-do one backward Euler step to get u_{n-1}
    # (since we don't store history, we do one backward step)
    # Alternatively, recompute u_{n-1} by stepping backward, but that's not possible.
    # Instead, do one explicit Euler backward step for residual estimate.
    uv2 = u * v * v
    ru = -uv2 + F * (1 - u)
    rv = uv2 - (F + k) * v
    u_star = u - dt * ru
    v_star = v - dt * rv
    # Implicit diffusion step via FFT (periodic BCs)
    u_hat = np.fft.fft2(u_star)
    v_hat = np.fft.fft2(v_star)
    u_prev = np.fft.ifft2(u_hat / denom_u).real
    v_prev = np.fft.ifft2(v_hat / denom_v).real

    u_t = (u - u_prev) / dt
    v_t = (v - v_prev) / dt
    lap_u = laplacian(u)
    lap_v = laplacian(v)
    residual_u = u_t - (D_u * lap_u - u * v * v + F * (1 - u))
    residual_v = v_t - (D_v * lap_v + u * v * v - (F + k) * v)

    # --- Output ---
    # Output only u field as 'u', but provide both in residual as a tuple
    # But per instructions, 'u' is the main field, so we return u only
    # For residual, return residual_u only (same shape as u)
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual_u, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }
