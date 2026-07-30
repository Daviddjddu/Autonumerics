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
    Nx = plan.get("spatial_discretization", {}).get("Nx", 150)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 150)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    dt = plan.get("time_stepping", {}).get("dt", 0.5)
    # Stability check for explicit reaction, implicit diffusion
    # Reaction terms are O(1), so dt=0.5 is reasonable for AB2
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    # Time output array
    t_array = np.linspace(t0, t1, Nt+1)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    D_u = float(params.get("D_u", 2e-5))
    D_v = float(params.get("D_v", 1e-5))
    F = float(params.get("F", 0.04))
    k = float(params.get("k", 0.06))

    # --- Initial condition ---
    # Evaluate initial condition expressions
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None and isinstance(ic_expr, str):
        try:
            ic_dict = eval(ic_expr, {"np": np})
            u0 = eval(ic_dict['u'], {"np": np, "x": X, "y": Y})
            v0 = eval(ic_dict['v'], {"np": np, "x": X, "y": Y})
        except Exception:
            # Fallback: smooth spot
            u0 = np.ones((Nx, Ny))
            v0 = np.zeros((Nx, Ny))
            mask = (np.abs(X-0.5) <= 0.05) & (np.abs(Y-0.5) <= 0.05)
            u0[mask] = 0.5
            v0[mask] = 0.25
    else:
        # Fallback: smooth spot
        u0 = np.ones((Nx, Ny))
        v0 = np.zeros((Nx, Ny))
        mask = (np.abs(X-0.5) <= 0.05) & (np.abs(Y-0.5) <= 0.05)
        u0[mask] = 0.5
        v0[mask] = 0.25

    # --- Helper functions ---
    def laplacian_periodic(U, dx, dy):
        # 2D central difference Laplacian with periodic BCs
        return (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )

    def crank_nicolson_2d_periodic(U, D, dt, dx, dy):
        # Crank-Nicolson for diffusion step with periodic BCs
        # (I - 0.5*dt*D*L) U^{n+1} = (I + 0.5*dt*D*L) U^{*}
        # Use ADI (Peaceman-Rachford) for efficiency and memory
        # For moderate Nx, Ny, can use dense tridiagonal solves
        alpha_x = 0.5 * dt * D / dx**2
        alpha_y = 0.5 * dt * D / dy**2

        # First half-step: implicit in x, explicit in y
        U_star = np.empty_like(U)
        for j in range(Ny):
            # For each row, solve tridiagonal periodic system in x
            rhs = (
                (1 + 2*alpha_y) * U[:, j]
                - alpha_y * (np.roll(U, -1, axis=1)[:, j] + np.roll(U, 1, axis=1)[:, j])
            )
            U_star[:, j] = solve_periodic_tridiag(Nx, 1 + 2*alpha_x, -alpha_x, rhs)
        # Second half-step: implicit in y, explicit in x
        U_new = np.empty_like(U)
        for i in range(Nx):
            rhs = (
                (1 + 2*alpha_x) * U_star[i, :]
                - alpha_x * (np.roll(U_star, -1, axis=0)[i, :] + np.roll(U_star, 1, axis=0)[i, :])
            )
            U_new[i, :] = solve_periodic_tridiag(Ny, 1 + 2*alpha_y, -alpha_y, rhs)
        return U_new

    def solve_periodic_tridiag(N, a, b, d):
        # Solve (a*I + b*P + b*P^T) x = d, where P is cyclic shift
        # This is a cyclic tridiagonal system: use Sherman-Morrison
        # a: main diagonal, b: off-diagonal (assumed constant)
        # d: RHS, shape (N,)
        # For small N, this is efficient enough
        # Construct standard tridiagonal
        ab = np.zeros((3, N))
        ab[0, 1:] = b  # upper diag
        ab[1, :] = a   # main diag
        ab[2, :-1] = b # lower diag
        # Periodic: last and first elements are coupled
        # Use Sherman-Morrison formula
        # Solve Ax = d, where A is tridiag with periodic BC
        # First, solve non-periodic system
        x = solve_tridiag(ab, d)
        # Now, correct for periodicity
        e1 = np.zeros(N)
        e1[0] = 1
        eN = np.zeros(N)
        eN[-1] = 1
        v = np.zeros(N)
        v[0] = b
        v[-1] = b
        # Solve A y = v
        y = solve_tridiag(ab, v)
        # Correction
        fact = (x[0] + x[-1]) / (1 + y[0] + y[-1])
        x -= fact * y
        return x

    def solve_tridiag(ab, d):
        # ab: shape (3, N), d: shape (N,)
        # ab[0]: upper, ab[1]: main, ab[2]: lower
        N = len(d)
        ac, bc, cc, dc = ab[0].copy(), ab[1].copy(), ab[2].copy(), d.copy()
        # Forward sweep
        for i in range(1, N):
            mc = cc[i-1] / bc[i-1]
            bc[i] = bc[i] - mc * ac[i-1]
            dc[i] = dc[i] - mc * dc[i-1]
        # Back substitution
        xc = np.zeros(N)
        xc[-1] = dc[-1] / bc[-1]
        for i in range(N-2, -1, -1):
            xc[i] = (dc[i] - ac[i] * xc[i+1]) / bc[i]
        return xc

    # --- Main time-stepping loop ---
    u = u0.copy()
    v = v0.copy()
    u_prev = u0.copy()
    v_prev = v0.copy()
    # For AB2, store previous reaction terms
    Ru_prev = np.zeros_like(u)
    Rv_prev = np.zeros_like(v)

    # Compute initial reaction terms
    Ru = -u * v**2 + F * (1 - u)
    Rv = u * v**2 - (F + k) * v

    Ru_prev[...] = Ru
    Rv_prev[...] = Rv

    # Only store final state
    for n in range(Nt):
        # 1. Reaction step (explicit, AB2)
        if n == 0:
            # First step: use forward Euler for reaction
            u_star = u + dt * Ru
            v_star = v + dt * Rv
        else:
            u_star = u + dt * (1.5 * Ru - 0.5 * Ru_prev)
            v_star = v + dt * (1.5 * Rv - 0.5 * Rv_prev)

        # 2. Diffusion step (Crank-Nicolson, ADI)
        u_new = crank_nicolson_2d_periodic(u_star, D_u, dt, dx, dy)
        v_new = crank_nicolson_2d_periodic(v_star, D_v, dt, dx, dy)

        # Prepare for next step
        u_prev[...] = u
        v_prev[...] = v
        Ru_prev[...] = Ru
        Rv_prev[...] = Rv
        u[...] = u_new
        v[...] = v_new

        # Update reaction terms for next step
        Ru = -u * v**2 + F * (1 - u)
        Rv = u * v**2 - (F + k) * v

    # --- Residual computation ---
    # Compute residuals for u and v at final state
    lap_u = laplacian_periodic(u, dx, dy)
    lap_v = laplacian_periodic(v, dx, dy)
    Ru_final = -u * v**2 + F * (1 - u)
    Rv_final = u * v**2 - (F + k) * v
    # Approximate time derivative using last two steps
    # (u - u_prev)/dt = D_u*lap_u + Ru_final
    res_u = (u - u_prev) / dt - (D_u * lap_u + Ru_final)
    res_v = (v - v_prev) / dt - (D_v * lap_v + Rv_final)
    # Stack residuals as last axis
    residual = np.stack([res_u, res_v], axis=-1)
    u_out = np.stack([u, v], axis=-1)

    # --- Output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x, "y": y},
        "t": np.array([t1]),
        "residual": residual
    }
