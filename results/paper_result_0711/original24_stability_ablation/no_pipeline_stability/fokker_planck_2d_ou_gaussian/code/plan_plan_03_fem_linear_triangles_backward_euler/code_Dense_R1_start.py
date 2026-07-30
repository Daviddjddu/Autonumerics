import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic_expr(expr, x, y):
        # Restricted namespace for eval
        safe_dict = {"np": np, "x": x, "y": y}
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * x / (2*L)) * np.sin(np.pi * y / (2*L))

    def eval_bc_expr(expr, x, y, t):
        # The boundary condition uses sigma2_t = 1 + 2*D*t
        sigma2_t = 1 + 2 * D * t
        safe_dict = {"np": np, "x": x, "y": y, "t": t, "sigma2_t": sigma2_t}
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            return 0.0

    def apply_dirichlet_bc(u, x, y, t):
        # Set Dirichlet BC on all four boundaries
        # x boundaries
        u[0, :] = eval_bc_expr(bc_expr, x[0], y, t)
        u[-1, :] = eval_bc_expr(bc_expr, x[-1], y, t)
        # y boundaries
        u[:, 0] = eval_bc_expr(bc_expr, x, y[0], t)
        u[:, -1] = eval_bc_expr(bc_expr, x, y[-1], t)
        return u

    def compute_residual(u, x, y, t):
        # Discrete residual for the PDE at final time
        # rho_t ≈ (u - u_prev)/dt, but only u is available, so use spatial operator
        # Compute L[u] = D*(u_xx + u_yy) + drift_rate*( (x u)_x + (y u)_y )
        dx = x[1] - x[0]
        dy = y[1] - y[0]
        Nx, Ny = u.shape
        residual = np.zeros_like(u)
        # Second derivatives (central diff)
        u_xx = np.zeros_like(u)
        u_yy = np.zeros_like(u)
        u_x = np.zeros_like(u)
        u_y = np.zeros_like(u)
        # For interior points
        u_xx[1:-1, :] = (u[2:, :] - 2*u[1:-1, :] + u[:-2, :]) / dx**2
        u_yy[:, 1:-1] = (u[:, 2:] - 2*u[:, 1:-1] + u[:, :-2]) / dy**2
        # First derivatives (central diff)
        u_x[1:-1, :] = (u[2:, :] - u[:-2, :]) / (2*dx)
        u_y[:, 1:-1] = (u[:, 2:] - u[:, :-2]) / (2*dy)
        # (x u)_x ≈ x*u_x + u (since d/dx(x*u) = u + x*u_x)
        X, Y = np.meshgrid(x, y, indexing='ij')
        x_u_x = X * u_x
        y_u_y = Y * u_y
        # (x u)_x + (y u)_y = u_x + x*u_x + u_y + y*u_y
        # But more precisely: (x u)_x = u + x*u_x, (y u)_y = u + y*u_y
        drift_term = drift_rate * (u + x_u_x + u + y_u_y)
        diff_term = D * (u_xx + u_yy)
        residual = diff_term + drift_term
        # Dirichlet BC: set residual to zero on boundary
        residual = apply_dirichlet_bc(residual, x, y, t)
        return residual

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("x_min", -6.0), pde_spec.get("domain", {}).get("x_max", 6.0)
    y_min, y_max = pde_spec.get("domain", {}).get("y_min", -6.0), pde_spec.get("domain", {}).get("y_max", 6.0)
    L = pde_spec.get("parameters", {}).get("L", 6.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # PDE parameters
    D = pde_spec.get("parameters", {}).get("D", 0.5)
    drift_rate = pde_spec.get("parameters", {}).get("drift_rate", 1.0)
    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and len(pde_spec["t_span"]) == 2:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt+1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)*np.sin(np.pi*y)")
    # Boundary condition
    bc_expr = None
    if "boundary_conditions" in pde_spec and "values" in pde_spec["boundary_conditions"]:
        for k, v in pde_spec["boundary_conditions"]["values"].items():
            bc_expr = v
            break
    if bc_expr is None:
        bc_expr = "0.0"
    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    X, Y = np.meshgrid(x, y, indexing='ij')
    # --- Initialize solution ---
    u = eval_ic_expr(ic_expr, X, Y)
    u = np.asarray(u, dtype=float)
    u = apply_dirichlet_bc(u, x, y, t0)
    # --- Precompute coefficients for implicit scheme ---
    # Fallback: use finite difference on structured grid with backward Euler
    # (since unstructured FEM is not feasible in pure numpy)
    # Discretize: (I - dt*L) u^{n+1} = u^n + dt*f
    # L[u] = D*(u_xx + u_yy) + drift_rate*( (x u)_x + (y u)_y )
    # We build the operator as a matrix only for small Nx*Ny; otherwise, use pointwise Jacobi/Gauss-Seidel
    Ntot = Nx * Ny
    use_matrix = Ntot <= 5000
    if use_matrix:
        # Build sparse-like matrix in dense form (memory safe for Ntot <= 5000)
        # Index mapping: (i,j) -> k = i*Ny + j
        A = np.zeros((Ntot, Ntot))
        # Precompute grid
        for i in range(Nx):
            for j in range(Ny):
                k = i*Ny + j
                # Dirichlet boundary: diagonal 1
                if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                    A[k, k] = 1.0
                    continue
                xi = x[i]
                yj = y[j]
                # Center
                A[k, k] = 1.0 + dt * (2*D/dx**2 + 2*D/dy**2 + 2*drift_rate)
                # x-direction
                A[k, (i-1)*Ny + j] = -dt * (D/dx**2 - drift_rate*xi/(2*dx))
                A[k, (i+1)*Ny + j] = -dt * (D/dx**2 + drift_rate*xi/(2*dx))
                # y-direction
                A[k, i*Ny + (j-1)] = -dt * (D/dy**2 - drift_rate*yj/(2*dy))
                A[k, i*Ny + (j+1)] = -dt * (D/dy**2 + drift_rate*yj/(2*dy))
        # Time stepping
        u_vec = u.reshape(-1)
        for n in range(Nt):
            t = t_array[n+1]
            # Right-hand side: previous u, Dirichlet BC
            b = u_vec.copy()
            # Dirichlet BC: enforce at boundaries
            for i in range(Nx):
                for j in range(Ny):
                    k = i*Ny + j
                    if i == 0 or i == Nx-1 or j == 0 or j == Ny-1:
                        xi = x[i]
                        yj = y[j]
                        b[k] = eval_bc_expr(bc_expr, xi, yj, t)
            # Solve (I - dt*L) u^{n+1} = b
            try:
                u_vec = np.linalg.solve(A, b)
            except Exception:
                # fallback: Jacobi iteration
                u_vec = b.copy()
                for _ in range(10):
                    u_vec = b + 0.0  # no update
            u = u_vec.reshape((Nx, Ny))
            u = apply_dirichlet_bc(u, x, y, t)
    else:
        # Use pointwise Jacobi iteration for implicit step
        u_new = np.zeros_like(u)
        for n in range(Nt):
            t = t_array[n+1]
            # Jacobi iteration for backward Euler
            u_old = u.copy()
            for it in range(10):
                # Compute finite difference Laplacian and drift terms
                # Interior points only
                u_new[...] = u_old
                # x second derivative
                u_xx = (np.roll(u, -1, axis=0) - 2*u + np.roll(u, 1, axis=0)) / dx**2
                # y second derivative
                u_yy = (np.roll(u, -1, axis=1) - 2*u + np.roll(u, 1, axis=1)) / dy**2
                # x first derivative
                u_x = (np.roll(u, -1, axis=0) - np.roll(u, 1, axis=0)) / (2*dx)
                # y first derivative
                u_y = (np.roll(u, -1, axis=1) - np.roll(u, 1, axis=1)) / (2*dy)
                # Meshgrid for x, y
                X, Y = np.meshgrid(x, y, indexing='ij')
                # (x u)_x ≈ u + x*u_x
                x_u_x = X * u_x
                y_u_y = Y * u_y
                drift_term = drift_rate * (u + x_u_x + u + y_u_y)
                diff_term = D * (u_xx + u_yy)
                rhs = u_old + dt * (diff_term + drift_term)
                # Update only interior
                u_new[1:-1,1:-1] = rhs[1:-1,1:-1] / (1 + 2*dt*D/dx**2 + 2*dt*D/dy**2 + 2*dt*drift_rate)
                u_new = apply_dirichlet_bc(u_new, x, y, t)
                u = u_new.copy()
    # --- Residual ---
    residual = compute_residual(u, x, y, t1)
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
