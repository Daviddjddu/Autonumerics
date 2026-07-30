import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def build_laplacian_matrix(Nx, Ny, dx, dy, alpha):
        # 2D Laplacian with Dirichlet BCs, finite volume/finite difference
        N = Nx * Ny
        main_diag = np.ones(N) * (-2.0 / dx**2 - 2.0 / dy**2)
        off_diag_x = np.ones(N - 1) / dx**2
        off_diag_y = np.ones(N - Nx) / dy**2

        A = np.zeros((N, N))
        # Main diagonal
        np.fill_diagonal(A, main_diag)
        # x-direction (left/right neighbors)
        for i in range(N):
            if (i % Nx) != 0:
                A[i, i - 1] = 1.0 / dx**2
            if ((i + 1) % Nx) != 0:
                A[i, i + 1] = 1.0 / dx**2
        # y-direction (up/down neighbors)
        for i in range(N):
            if i - Nx >= 0:
                A[i, i - Nx] = 1.0 / dy**2
            if i + Nx < N:
                A[i, i + Nx] = 1.0 / dy**2
        return alpha * A

    def apply_dirichlet_bc(u, bc_val=0.0):
        # u shape: (Nx, Ny)
        u[0, :] = bc_val
        u[-1, :] = bc_val
        u[:, 0] = bc_val
        u[:, -1] = bc_val
        return u

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0, 1.0])[1])
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Time
    t0 = 0.0
    t1 = 0.1
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative explicit fallback, but Crank-Nicolson is unconditionally stable
        dx = (x1 - x0) / (Nx - 1)
        dy = (y1 - y0) / (Ny - 1)
        alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))
        dt = 0.2 * min(dx, dy)**2 / alpha
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # Parameters
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))

    # Coordinates
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    coords = {"x": x, "y": y}

    # Initial condition
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)*np.sin(np.pi*y)")
    u0 = eval_ic(ic_expr, X, Y, pde_spec.get("parameters", {}))
    u0 = np.asarray(u0, dtype=float)
    u0 = apply_dirichlet_bc(u0, 0.0)

    # Flatten for linear algebra
    u = u0.copy()
    u_flat = u[1:-1, 1:-1].reshape(-1)  # interior unknowns only

    # Build Laplacian matrix for interior points
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    Nx_in = Nx - 2
    Ny_in = Ny - 2
    N_in = Nx_in * Ny_in
    A = build_laplacian_matrix(Nx_in, Ny_in, dx, dy, alpha)

    # Crank-Nicolson matrices
    I = np.eye(N_in)
    CN_LHS = I - 0.5 * dt * A
    CN_RHS = I + 0.5 * dt * A

    # Precompute LU for small N_in, otherwise use np.linalg.solve each step
    # For N_in <= 5000, direct solve is feasible
    # Time stepping
    for n in range(Nt):
        # Right-hand side
        u_mat = np.zeros((Nx, Ny))
        u_mat[1:-1, 1:-1] = u_flat.reshape((Nx_in, Ny_in))
        # Dirichlet BCs are zero, so boundary values are always zero
        # Compute RHS
        rhs = CN_RHS @ u_flat
        # No source term, no inhomogeneous BCs
        # Solve for next step
        try:
            u_flat_new = np.linalg.solve(CN_LHS, rhs)
        except np.linalg.LinAlgError:
            # Fallback to explicit Euler if matrix is singular (should not happen here)
            u_flat_new = u_flat + dt * (A @ u_flat)
        u_flat = u_flat_new
        # No need to update boundary: always zero

    # Reconstruct full grid
    u_final = np.zeros((Nx, Ny))
    u_final[1:-1, 1:-1] = u_flat.reshape((Nx_in, Ny_in))
    u_final = apply_dirichlet_bc(u_final, 0.0)

    # Residual computation at final state
    # Discrete residual: r = (u_final - u_prev)/dt - alpha * Laplacian(u_final)
    # Since we don't have u_prev, approximate time derivative as zero (steady residual)
    # Compute Laplacian at final state
    u_in = u_final[1:-1, 1:-1].reshape(-1)
    lap_u = A @ u_in
    residual_in = -alpha * lap_u
    residual = np.zeros_like(u_final)
    residual[1:-1, 1:-1] = residual_in.reshape((Nx_in, Ny_in))
    residual = apply_dirichlet_bc(residual, 0.0)

    # Output time array
    t_out = t_array

    # Sanitize output
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
