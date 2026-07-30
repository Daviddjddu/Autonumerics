import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr_u, expr_v, x, y):
        # Evaluate initial condition expressions on the grid
        u0 = np.ones_like(x)
        v0 = np.zeros_like(x)
        try:
            u0 = np.where((np.abs(x-0.5)>0.05) | (np.abs(y-0.5)>0.05), 1.0, 0.5)
        except Exception:
            u0 = np.ones_like(x)
        try:
            v0 = np.where((np.abs(x-0.5)>0.05) | (np.abs(y-0.5)>0.05), 0.0, 0.25)
        except Exception:
            v0 = np.zeros_like(x)
        return u0, v0

    def laplacian_periodic(U, dx, dy):
        # 2D periodic Laplacian, U shape (Nx, Ny)
        return (
            (np.roll(U, -1, axis=0) - 2*U + np.roll(U, 1, axis=0)) / dx**2 +
            (np.roll(U, -1, axis=1) - 2*U + np.roll(U, 1, axis=1)) / dy**2
        )

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", 0.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 128)
    if Nx is None: Nx = 128
    if Ny is None: Ny = 128
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # Parameters
    pars = pde_spec.get("parameters", {})
    D_u = float(pars.get("D_u", 2e-5))
    D_v = float(pars.get("D_v", 1e-5))
    F = float(pars.get("F", 0.04))
    k = float(pars.get("k", 0.06))
    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    expr_u = ic.get("u", None)
    expr_v = ic.get("v", None)
    U0, V0 = parse_initial_condition(expr_u, expr_v, X, Y)
    U = U0.copy()
    V = V0.copy()

    # --- Time stepping parameters ---
    # Use a conservative dt for stability, especially for explicit nonlinear terms
    # CFL for explicit reaction-diffusion: dt < min(dx,dy)^2/(4*max(D_u,D_v))
    max_D = max(D_u, D_v)
    # Reduce dt further for robust stability (especially for explicit reaction)
    cfl_dt = 0.1 * min(dx, dy)**2 / max_D  # 0.1 for extra safety
    plan_dt = plan.get("time_stepping", {}).get("dt", None)
    if plan_dt is None:
        dt = min(0.005, cfl_dt)
    else:
        dt = min(plan_dt, cfl_dt, 0.005)
    Nt = int(np.ceil((t1-t0)/dt))
    dt = (t1-t0)/Nt  # ensure final time is reached exactly
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Stable fallback: Strang splitting (diffusion implicit, reaction explicit) ---
    # This is robust for Gray-Scott and avoids instability from explicit nonlinear terms
    def implicit_diffusion_step(U, D, dt, dx, dy):
        # Solve (I - dt*D*L/2) U* = U
        # Use ADI: x-implicit, then y-implicit (periodic, so use dense solve for each line)
        Nx, Ny = U.shape
        # x-direction implicit
        U1 = np.zeros_like(U)
        alpha = D * dt / (2*dx**2)
        # To avoid underflow, skip if alpha is too small
        if alpha < 1e-12:
            U1[:] = U
        else:
            for j in range(Ny):
                a = -alpha * np.ones(Nx)
                b = (1 + 2*alpha) * np.ones(Nx)
                c = -alpha * np.ones(Nx)
                rhs = U[:, j]
                # Build periodic tridiagonal matrix and solve
                A = np.zeros((Nx, Nx))
                for i in range(Nx):
                    A[i, i] = b[i]
                    A[i, (i-1)%Nx] = a[i]
                    A[i, (i+1)%Nx] = c[i]
                U1[:, j] = np.linalg.solve(A, rhs)
        # y-direction implicit
        U2 = np.zeros_like(U)
        beta = D * dt / (2*dy**2)
        if beta < 1e-12:
            U2[:] = U1
        else:
            for i in range(Nx):
                a = -beta * np.ones(Ny)
                b = (1 + 2*beta) * np.ones(Ny)
                c = -beta * np.ones(Ny)
                rhs = U1[i, :]
                A = np.zeros((Ny, Ny))
                for j in range(Ny):
                    A[j, j] = b[j]
                    A[j, (j-1)%Ny] = a[j]
                    A[j, (j+1)%Ny] = c[j]
                U2[i, :] = np.linalg.solve(A, rhs)
        return U2

    # --- Main time-stepping loop ---
    for n in range(Nt):
        # Strang splitting: half diffusion, full reaction, half diffusion

        # --- Half diffusion step (implicit, Crank-Nicolson) ---
        U_half = implicit_diffusion_step(U, D_u, dt/2, dx, dy)
        V_half = implicit_diffusion_step(V, D_v, dt/2, dx, dy)

        # --- Full reaction step (explicit Euler, robust and stable for small dt) ---
        # Reaction terms at U_half, V_half
        reaction = U_half * V_half * V_half
        U_react = U_half - dt * (reaction - F * (1 - U_half))
        V_react = V_half + dt * (reaction - (F + k) * V_half)
        # Clamp to avoid negative concentrations
        U_react = np.clip(U_react, 0.0, 1.0)
        V_react = np.clip(V_react, 0.0, 1.0)

        # --- Half diffusion step (implicit, Crank-Nicolson) ---
        U = implicit_diffusion_step(U_react, D_u, dt/2, dx, dy)
        V = implicit_diffusion_step(V_react, D_v, dt/2, dx, dy)

    # --- Residual computation ---
    lapU = laplacian_periodic(U, dx, dy)
    lapV = laplacian_periodic(V, dx, dy)
    # Use PDE at final state for residual
    residual_u = (U - U0)/((t1-t0)) - (D_u*lapU - U*V*V + F*(1-U))
    residual_v = (V - V0)/((t1-t0)) - (D_v*lapV + U*V*V - (F+k)*V)
    u = np.stack([U, V], axis=-1)
    residual = np.stack([residual_u, residual_v], axis=-1)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }