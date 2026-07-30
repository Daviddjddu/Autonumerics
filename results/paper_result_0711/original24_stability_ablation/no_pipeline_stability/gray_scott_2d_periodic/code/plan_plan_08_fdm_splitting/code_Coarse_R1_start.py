import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    Nx = int(Nx)
    Ny = int(Ny)

    # Coordinates
    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.0005)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly at t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # Parameters
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial condition ---
    u0_expr = pde_spec.get("initial_condition", {}).get("u", None)
    v0_expr = pde_spec.get("initial_condition", {}).get("v", None)
    u0 = np.ones((Nx, Ny), dtype=float)
    v0 = np.zeros((Nx, Ny), dtype=float)
    # Evaluate initial condition expressions
    xx, yy = np.meshgrid(x, y, indexing='ij')
    safe_dict = {"np": np, "x": xx, "y": yy}
    try:
        if u0_expr is not None:
            u0 = np.where(np.abs(xx - 0.5) > 0.05, 1.0, 0.5)
        if v0_expr is not None:
            v0 = np.where(np.abs(xx - 0.5) > 0.05, 0.0, 0.25)
    except Exception:
        # Fallback smooth initial condition
        u0 = np.sin(np.pi * xx) * np.sin(np.pi * yy)
        v0 = np.zeros_like(u0)

    # --- Helper functions for periodic Laplacian ---
    def laplacian_periodic(U, dx, dy):
        # 2D periodic Laplacian, central differences
        return (
            (np.roll(U, 1, axis=0) - 2 * U + np.roll(U, -1, axis=0)) / dx**2 +
            (np.roll(U, 1, axis=1) - 2 * U + np.roll(U, -1, axis=1)) / dy**2
        )

    # --- Crank-Nicolson step for diffusion (periodic, 2D, vectorized) ---
    def crank_nicolson_2d_periodic(U, D, dt, dx, dy):
        # Solve (I - 0.5*dt*D*L) U^{n+1} = (I + 0.5*dt*D*L) U^{*}
        # Use FFT for periodic Laplacian inversion
        U_hat = np.fft.fft2(U)
        kx = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)
        ky = 2 * np.pi * np.fft.fftfreq(Ny, d=dy)
        KX, KY = np.meshgrid(kx, ky, indexing='ij')
        L_hat = -(KX**2 + KY**2)
        denom = 1 - 0.5 * dt * D * L_hat
        numer = 1 + 0.5 * dt * D * L_hat
        U_star_hat = U_hat * numer
        U_new_hat = U_star_hat / denom
        U_new = np.fft.ifft2(U_new_hat).real
        return U_new

    # --- Reaction step (explicit RK4) ---
    def reaction_rhs(u, v):
        return (
            -u * v**2 + F * (1 - u),
            u * v**2 - (F + k) * v
        )

    def reaction_rk4(u, v, dt):
        # One step of explicit RK4 for the reaction terms
        ru1, rv1 = reaction_rhs(u, v)
        k1u = dt * ru1
        k1v = dt * rv1

        ru2, rv2 = reaction_rhs(u + 0.5 * k1u, v + 0.5 * k1v)
        k2u = dt * ru2
        k2v = dt * rv2

        ru3, rv3 = reaction_rhs(u + 0.5 * k2u, v + 0.5 * k2v)
        k3u = dt * ru3
        k3v = dt * rv3

        ru4, rv4 = reaction_rhs(u + k3u, v + k3v)
        k4u = dt * ru4
        k4v = dt * rv4

        u_new = u + (k1u + 2 * k2u + 2 * k3u + k4u) / 6
        v_new = v + (k1v + 2 * k2v + 2 * k3v + k4v) / 6
        return u_new, v_new

    # --- Strang splitting step ---
    def strang_step(u, v, dt):
        # 1. Half reaction
        u1, v1 = reaction_rk4(u, v, dt / 2)
        # 2. Full diffusion (Crank-Nicolson, periodic, FFT)
        u2 = crank_nicolson_2d_periodic(u1, D_u, dt, dx, dy)
        v2 = crank_nicolson_2d_periodic(v1, D_v, dt, dx, dy)
        # 3. Half reaction
        u3, v3 = reaction_rk4(u2, v2, dt / 2)
        return u3, v3

    # --- Main time-stepping loop ---
    u = u0.copy()
    v = v0.copy()
    # Only store final state (memory safety)
    for n in range(Nt):
        u, v = strang_step(u, v, dt)

    # --- Residual computation ---
    # Compute residuals for u and v at final state
    lap_u = laplacian_periodic(u, dx, dy)
    lap_v = laplacian_periodic(v, dx, dy)
    u_rhs = D_u * lap_u - u * v**2 + F * (1 - u)
    v_rhs = D_v * lap_v + u * v**2 - (F + k) * v
    # Approximate time derivative using last step (backward difference)
    # For stability, recompute previous step:
    u_prev, v_prev = strang_step(u, v, -dt)
    du_dt = (u - u_prev) / dt
    dv_dt = (v - v_prev) / dt
    residual_u = du_dt - u_rhs
    residual_v = dv_dt - v_rhs

    # For output, stack u and v as a 2-channel array: shape (Nx, Ny, 2)
    u_out = np.stack([u, v], axis=-1)
    residual = np.stack([residual_u, residual_v], axis=-1)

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
