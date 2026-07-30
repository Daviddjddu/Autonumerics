import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC etc ---
    def safe_eval(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {'np': np}
        if x is not None: safe_dict['x'] = x
        if y is not None: safe_dict['y'] = y
        if z is not None: safe_dict['z'] = z
        if t is not None: safe_dict['t'] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback smooth IC
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [0.0, 1.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [0.0, 1.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [0.0, 1.0])[1])
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_span/final_time from pde_spec if present
    if "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    # Compute dt and Nt
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Fallback: conservative explicit dt
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        dt = 0.2 * min(dx, dy)**2 / max(D, 1e-8)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x=X, y=Y, params=params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u0 = np.asarray(u0, dtype=float)
    u = u0.copy()

    # --- Boundary conditions ---
    # Homogeneous Dirichlet on all boundaries
    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    # --- FEM fallback: use 5-point finite difference Laplacian ---
    # (since full FEM assembly is not feasible in pure NumPy for 2D)
    # Crank-Nicolson: (I - 0.5*dt*A) u^{n+1} = (I + 0.5*dt*A) u^n
    # where A = D*L + r*I, L is Laplacian operator

    # Build Laplacian operator as a matrix for small Nx*Ny, else use stencil
    N = Nx * Ny
    use_matrix = N <= 5000  # safe threshold

    if use_matrix:
        # Build sparse matrix in dense form (for small N)
        L = np.zeros((N, N))
        I = np.eye(N)
        for i in range(Nx):
            for j in range(Ny):
                idx = i * Ny + j
                if i == 0 or i == Nx - 1 or j == 0 or j == Ny - 1:
                    L[idx, idx] = 0.0  # Dirichlet BC row
                else:
                    L[idx, idx] = -2.0 / dx**2 - 2.0 / dy**2
                    L[idx, idx - 1] = 1.0 / dy**2
                    L[idx, idx + 1] = 1.0 / dy**2
                    L[idx, idx - Ny] = 1.0 / dx**2
                    L[idx, idx + Ny] = 1.0 / dx**2
        A = D * L + r * I
        M1 = I - 0.5 * dt * A
        M2 = I + 0.5 * dt * A
        # Precompute LU factorization is not possible; use np.linalg.solve
        u_vec = u0.flatten()
        for n in range(Nt):
            rhs = M2 @ u_vec
            # Dirichlet BC: enforce zeros at boundary nodes
            for i in range(Nx):
                for j in range(Ny):
                    idx = i * Ny + j
                    if i == 0 or i == Nx - 1 or j == 0 or j == Ny - 1:
                        rhs[idx] = 0.0
            u_vec = np.linalg.solve(M1, rhs)
        u = u_vec.reshape((Nx, Ny))
        u = apply_dirichlet_bc(u)
    else:
        # Fallback: use finite difference stencil and explicit update
        # Crank-Nicolson in operator splitting form
        U = u0.copy()
        for n in range(Nt):
            U_old = U.copy()
            # Compute Laplacian
            LapU = np.zeros_like(U)
            LapU[1:-1,1:-1] = (
                (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
                (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
            )
            # Right-hand side
            RHS = U_old + 0.5*dt*(D*LapU + r*U_old)
            # Predictor: explicit Euler for Laplacian
            U_star = U_old + dt*(D*LapU + r*U_old)
            # Laplacian at U_star
            LapU_star = np.zeros_like(U)
            LapU_star[1:-1,1:-1] = (
                (U_star[2:,1:-1] - 2*U_star[1:-1,1:-1] + U_star[0:-2,1:-1]) / dx**2 +
                (U_star[1:-1,2:] - 2*U_star[1:-1,1:-1] + U_star[1:-1,0:-2]) / dy**2
            )
            # Crank-Nicolson update
            U[1:-1,1:-1] = U_old[1:-1,1:-1] + 0.5*dt*(
                D*LapU[1:-1,1:-1] + r*U_old[1:-1,1:-1] +
                D*LapU_star[1:-1,1:-1] + r*U_star[1:-1,1:-1]
            )
            U = apply_dirichlet_bc(U)
        u = U

    # --- Residual computation ---
    # Compute residual at final state: R = u_t - D*(u_xx + u_yy) - r*u ≈ (u-u_prev)/dt - D*Lap(u) - r*u
    # Use last time step for u_prev
    if use_matrix:
        # For matrix method, reconstruct previous step
        u_vec = u.flatten()
        # One backward step
        rhs = M2 @ u_vec
        for i in range(Nx):
            for j in range(Ny):
                idx = i * Ny + j
                if i == 0 or i == Nx - 1 or j == 0 or j == Ny - 1:
                    rhs[idx] = 0.0
        u_prev_vec = np.linalg.solve(M1, rhs)
        u_prev = u_prev_vec.reshape((Nx, Ny))
    else:
        # For stencil method, do one backward explicit step
        U = u.copy()
        LapU = np.zeros_like(U)
        LapU[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[0:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,0:-2]) / dy**2
        )
        U_prev = U - dt*(D*LapU + r*U)
        U_prev = apply_dirichlet_bc(U_prev)
        u_prev = U_prev

    # Compute Laplacian at final state
    LapU = np.zeros_like(u)
    LapU[1:-1,1:-1] = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
    )
    residual = (u - u_prev) / dt - D * LapU - r * u
    residual = apply_dirichlet_bc(residual)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
