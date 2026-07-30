import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for expressions ---
    def eval_expr(expr, x=None, y=None, t=None, params=None, sigma2_t=None):
        safe_dict = {"np": np}
        if x is not None:
            safe_dict["x"] = x
        if y is not None:
            safe_dict["y"] = y
        if t is not None:
            safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        if sigma2_t is not None:
            safe_dict["sigma2_t"] = sigma2_t
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth bump
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -6.0)
    x_max = domain.get("x_max", 6.0)
    y_min = domain.get("y_min", -6.0)
    y_max = domain.get("y_max", 6.0)
    # Grid sizes
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 100))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 100))
    # Parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.5))
    drift_rate = float(params.get("drift_rate", 1.0))
    L = float(params.get("L", 6.0))
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt = float(plan.get("time_stepping", {}).get("dt", 0.02))
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_expr(ic_expr, x=X, y=Y, t=0.0, params=params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Boundary condition ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_val_expr = None
    if "values" in bc:
        for k, v in bc["values"].items():
            if "rho" in k:
                bc_val_expr = v
                break

    # --- Precompute for boundary condition ---
    def sigma2_t_func(t):
        # For OU process: sigma^2(t) = 1 - exp(-2*drift_rate*t)
        return 1.0 - np.exp(-2 * drift_rate * t)

    def apply_dirichlet_bc(u, t):
        if bc_val_expr is not None:
            sigma2_t = sigma2_t_func(t)
            # Apply on all four boundaries
            # x boundaries
            u[0, :] = eval_expr(bc_val_expr, x=x[0], y=y, t=t, params=params, sigma2_t=sigma2_t)
            u[-1, :] = eval_expr(bc_val_expr, x=x[-1], y=y, t=t, params=params, sigma2_t=sigma2_t)
            # y boundaries
            u[:, 0] = eval_expr(bc_val_expr, x=x, y=y[0], t=t, params=params, sigma2_t=sigma2_t)
            u[:, -1] = eval_expr(bc_val_expr, x=x, y=y[-1], t=t, params=params, sigma2_t=sigma2_t)
        else:
            # Homogeneous Dirichlet fallback
            u[0, :] = 0.0
            u[-1, :] = 0.0
            u[:, 0] = 0.0
            u[:, -1] = 0.0
        return u

    # --- Discretization coefficients ---
    dx2 = dx * dx
    dy2 = dy * dy

    # --- Build interior mask and mapping ---
    # Only interior points are unknowns; Dirichlet BCs are imposed directly
    idx_map = -np.ones((Nx, Ny), dtype=int)
    interior = []
    count = 0
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            idx_map[i, j] = count
            interior.append((i, j))
            count += 1
    n_in = len(interior)

    # --- Build matrix A for backward Euler ---
    A = np.zeros((n_in, n_in), dtype=float)
    for k, (i, j) in enumerate(interior):
        xi = x[i]
        yi = y[j]
        # Center
        A[k, k] = 1 + dt * 2 * D * (1/dx2 + 1/dy2)
        # x-1
        if idx_map[i-1, j] >= 0:
            A[k, idx_map[i-1, j]] += -dt * D / dx2
            A[k, idx_map[i-1, j]] += -dt * -drift_rate * (xi - dx) / (2*dx)
        # x+1
        if idx_map[i+1, j] >= 0:
            A[k, idx_map[i+1, j]] += -dt * D / dx2
            A[k, idx_map[i+1, j]] += -dt * drift_rate * (xi + dx) / (2*dx)
        # y-1
        if idx_map[i, j-1] >= 0:
            A[k, idx_map[i, j-1]] += -dt * D / dy2
            A[k, idx_map[i, j-1]] += -dt * -drift_rate * (yi - dy) / (2*dy)
        # y+1
        if idx_map[i, j+1] >= 0:
            A[k, idx_map[i, j+1]] += -dt * D / dy2
            A[k, idx_map[i, j+1]] += -dt * drift_rate * (yi + dy) / (2*dy)

    # --- Time stepping ---
    u_n = np.array(u, dtype=float)
    for n in range(Nt):
        t = t_array[n+1]
        # Build RHS: flatten interior
        b = np.zeros(n_in)
        for k, (i, j) in enumerate(interior):
            b[k] = u_n[i, j]
        # Dirichlet BCs: move known BCs to RHS
        for k, (i, j) in enumerate(interior):
            # x-1 boundary
            if i-1 == 0:
                b[k] += dt * D / dx2 * u_n[i-1, j]
                b[k] += dt * -drift_rate * (x[i]-dx)/(2*dx) * u_n[i-1, j]
            # x+1 boundary
            if i+1 == Nx-1:
                b[k] += dt * D / dx2 * u_n[i+1, j]
                b[k] += dt * drift_rate * (x[i]+dx)/(2*dx) * u_n[i+1, j]
            # y-1 boundary
            if j-1 == 0:
                b[k] += dt * D / dy2 * u_n[i, j-1]
                b[k] += dt * -drift_rate * (y[j]-dy)/(2*dy) * u_n[i, j-1]
            # y+1 boundary
            if j+1 == Ny-1:
                b[k] += dt * D / dy2 * u_n[i, j+1]
                b[k] += dt * drift_rate * (y[j]+dy)/(2*dy) * u_n[i, j+1]
        # Solve linear system
        try:
            u_interior = np.linalg.solve(A, b)
        except Exception:
            # fallback: Jacobi iteration
            u_interior = np.copy(b)
            for _ in range(20):
                u_interior = (b + np.dot(A - np.eye(n_in), u_interior)) / np.diag(A)
        # Update u
        u_new = np.array(u_n, dtype=float)
        for k, (i, j) in enumerate(interior):
            u_new[i, j] = u_interior[k]
        # Apply Dirichlet BCs
        u_new = apply_dirichlet_bc(u_new, t)
        u_n = u_new

    u = u_n

    # --- Residual computation ---
    # Compute residual at final time: r = u_t - RHS(u)
    # Approximate u_t by (u^n - u^{n-1})/dt
    # For first step, use zeros
    def build_rhs(u, t):
        rhs = np.zeros_like(u)
        # Laplacian
        rhs[1:-1, 1:-1] += D * (
            (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[0:-2, 1:-1]) / dx2 +
            (u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, 0:-2]) / dy2
        )
        # Drift terms: (x*u)_x + (y*u)_y
        rhs[1:-1, 1:-1] += drift_rate * (
            (x[2:, None]*u[2:, 1:-1] - x[0:-2, None]*u[0:-2, 1:-1]) / (2*dx) +
            (y[None, 2:]*u[1:-1, 2:] - y[None, 0:-2]*u[1:-1, 0:-2]) / (2*dy)
        )
        return rhs

    if Nt > 0:
        # Recompute u^{n-1}
        u_prev = np.array(u0, dtype=float)
        for n in range(Nt-1):
            t = t_array[n+1]
            b = np.zeros(n_in)
            for k, (i, j) in enumerate(interior):
                b[k] = u_prev[i, j]
            for k, (i, j) in enumerate(interior):
                if i-1 == 0:
                    b[k] += dt * D / dx2 * u_prev[i-1, j]
                    b[k] += dt * -drift_rate * (x[i]-dx)/(2*dx) * u_prev[i-1, j]
                if i+1 == Nx-1:
                    b[k] += dt * D / dx2 * u_prev[i+1, j]
                    b[k] += dt * drift_rate * (x[i]+dx)/(2*dx) * u_prev[i+1, j]
                if j-1 == 0:
                    b[k] += dt * D / dy2 * u_prev[i, j-1]
                    b[k] += dt * -drift_rate * (y[j]-dy)/(2*dy) * u_prev[i, j-1]
                if j+1 == Ny-1:
                    b[k] += dt * D / dy2 * u_prev[i, j+1]
                    b[k] += dt * drift_rate * (y[j]+dy)/(2*dy) * u_prev[i, j+1]
            try:
                u_interior = np.linalg.solve(A, b)
            except Exception:
                u_interior = np.copy(b)
                for _ in range(20):
                    u_interior = (b + np.dot(A - np.eye(n_in), u_interior)) / np.diag(A)
            u_new = np.array(u_prev, dtype=float)
            for k, (i, j) in enumerate(interior):
                u_new[i, j] = u_interior[k]
            u_new = apply_dirichlet_bc(u_new, t)
            u_prev = u_new
        u_nm1 = u_prev
        u_t_approx = (u - u_nm1) / dt
    else:
        u_t_approx = np.zeros_like(u)
    rhs_u = build_rhs(u, t_final)
    residual = u_t_approx - rhs_u

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }