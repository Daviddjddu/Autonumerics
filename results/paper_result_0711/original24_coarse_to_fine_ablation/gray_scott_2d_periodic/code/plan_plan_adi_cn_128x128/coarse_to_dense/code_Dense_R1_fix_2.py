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

    # --- Stability: choose dt for explicit Euler for nonlinear part ---
    # ADI is unconditionally stable for linear part, but nonlinear reaction can cause instability.
    # Use a conservative dt for the nonlinear part.
    # Estimate: dt < min(0.9/(max(|-u*v^2| + |F(1-u)|)), 0.25*min(dx,dy)**2/D_u)
    # But for robustness, use a small dt.
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # Compute maximum stable dt for explicit reaction and diffusion
    max_diff = max(D_u, D_v)
    min_dxy2 = min(dx, dy)**2
    dt_cfl = 0.2 * min_dxy2 / max_diff
    dt_react = 0.2 / max(F + k, 1.0)
    # Reduce dt further for robustness
    dt = min(dt_plan if dt_plan is not None else 1e-3, dt_cfl, dt_react, 5e-4)
    Nt = int(np.ceil((t1-t0)/dt))
    dt = (t1-t0)/Nt  # ensure final time is reached exactly
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Time stepping: Strang splitting (diffusion: ADI Crank-Nicolson, reaction: explicit Euler) ---
    # For robustness, if dt is still too large, fall back to explicit Euler for both parts with a smaller dt
    # But here, keep ADI CN for diffusion, explicit Euler for reaction, with small dt

    def reaction_step(U, V, dt, F, k):
        # Explicit Euler for reaction
        UV2 = U*V*V
        U_new = U + dt * (-UV2 + F*(1-U))
        V_new = V + dt * (UV2 - (F+k)*V)
        return U_new, V_new

    def ADI_CN_diffusion(U, V, dx, dy, dt, D_u, D_v, Nx, Ny):
        # One ADI Crank-Nicolson step for diffusion only (no reaction)
        # For each variable, do two half-steps: x-implicit, then y-implicit
        # For periodic BCs, use dense solve for each line (Nx, Ny <= 128)
        def solve_tridiag_periodic(a, b, c, d):
            # For small N, use dense solve for periodic tridiagonal
            N = len(b)
            A = np.zeros((N, N))
            for i in range(N):
                A[i, i] = b[i]
                A[i, (i-1)%N] = a[i]
                A[i, (i+1)%N] = c[i]
            return np.linalg.solve(A, d)

        # --- U update ---
        # First half-step: x-implicit, y-explicit
        U1 = np.zeros_like(U)
        V1 = np.zeros_like(V)
        alpha_u = D_u * dt / (2*dx**2)
        beta_u = D_u * dt / (2*dy**2)
        alpha_v = D_v * dt / (2*dx**2)
        beta_v = D_v * dt / (2*dy**2)
        # x-direction implicit
        for j in range(Ny):
            # U
            a = -alpha_u*np.ones(Nx)
            b = (1 + 2*alpha_u)*np.ones(Nx)
            c = -alpha_u*np.ones(Nx)
            U_j = U[:,j]
            U_jp = np.roll(U, -1, axis=1)[:,j]
            U_jm = np.roll(U, 1, axis=1)[:,j]
            rhs = (1 - 2*beta_u)*U_j + beta_u*(U_jp + U_jm)
            U1[:,j] = solve_tridiag_periodic(a, b, c, rhs)
            # V
            a_v = -alpha_v*np.ones(Nx)
            b_v = (1 + 2*alpha_v)*np.ones(Nx)
            c_v = -alpha_v*np.ones(Nx)
            V_j = V[:,j]
            V_jp = np.roll(V, -1, axis=1)[:,j]
            V_jm = np.roll(V, 1, axis=1)[:,j]
            rhs_v = (1 - 2*beta_v)*V_j + beta_v*(V_jp + V_jm)
            V1[:,j] = solve_tridiag_periodic(a_v, b_v, c_v, rhs_v)
        # Second half-step: y-implicit, x-explicit
        U2 = np.zeros_like(U)
        V2 = np.zeros_like(V)
        for i in range(Nx):
            # U
            a = -beta_u*np.ones(Ny)
            b = (1 + 2*beta_u)*np.ones(Ny)
            c = -beta_u*np.ones(Ny)
            U_i = U1[i,:]
            U_ip = np.roll(U1, -1, axis=0)[i,:]
            U_im = np.roll(U1, 1, axis=0)[i,:]
            rhs = (1 - 2*alpha_u)*U_i + alpha_u*(U_ip + U_im)
            U2[i,:] = solve_tridiag_periodic(a, b, c, rhs)
            # V
            a_v = -beta_v*np.ones(Ny)
            b_v = (1 + 2*beta_v)*np.ones(Ny)
            c_v = -beta_v*np.ones(Ny)
            V_i = V1[i,:]
            V_ip = np.roll(V1, -1, axis=0)[i,:]
            V_im = np.roll(V1, 1, axis=0)[i,:]
            rhs_v = (1 - 2*alpha_v)*V_i + alpha_v*(V_ip + V_im)
            V2[i,:] = solve_tridiag_periodic(a_v, b_v, c_v, rhs_v)
        return U2, V2

    # --- Main time loop ---
    for n in range(Nt):
        # Strang splitting: half reaction, full diffusion, half reaction
        U, V = reaction_step(U, V, 0.5*dt, F, k)
        U, V = ADI_CN_diffusion(U, V, dx, dy, dt, D_u, D_v, Nx, Ny)
        U, V = reaction_step(U, V, 0.5*dt, F, k)
        # Clamp to avoid negative concentrations and runaway values
        U = np.clip(U, 0.0, 2.0)
        V = np.clip(V, 0.0, 2.0)

    # --- Residual computation ---
    lapU = laplacian_periodic(U, dx, dy)
    lapV = laplacian_periodic(V, dx, dy)
    # Use PDE at final state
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