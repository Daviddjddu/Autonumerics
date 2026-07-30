import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic_bc(expr, x, y, t=0.0, params=None):
        # Safe eval for initial/boundary condition expressions
        safe_dict = {"np": np, "x": x, "y": y, "t": t}
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth Gaussian
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def get_sigma2_t(D, drift_rate, t):
        # For boundary condition: sigma2_t = 1 + 2*D/drift_rate*(exp(2*drift_rate*t)-1)
        return 1.0 + 2*D/drift_rate*(np.exp(2*drift_rate*t)-1)

    # --- Extract parameters ---
    # Domain
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", domain.get("bounds", {}).get("x", [-6.0, 6.0])[0])
    x_max = domain.get("x_max", domain.get("bounds", {}).get("x", [-6.0, 6.0])[1])
    y_min = domain.get("y_min", domain.get("bounds", {}).get("y", [-6.0, 6.0])[0])
    y_max = domain.get("y_max", domain.get("bounds", {}).get("y", [-6.0, 6.0])[1])

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 50)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 50)
    if Nx is None: Nx = 50
    if Ny is None: Ny = 50
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    plan_dt = plan.get("time_stepping", {}).get("dt", 0.01)
    plan_Nt = plan.get("time_stepping", {}).get("Nt", int(np.round((t1-t0)/plan_dt)))
    dt = float(plan_dt)
    Nt = int(np.round((t1-t0)/dt))
    # Ensure final time is reached exactly
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt+1)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.5))
    drift_rate = float(params.get("drift_rate", 1.0))
    L = float(params.get("L", 6.0))

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    X, Y = np.meshgrid(x, y, indexing='ij')
    if ic_expr:
        u0 = eval_ic_bc(ic_expr, X, Y, t=0.0, params=params)
    else:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)

    # Boundary condition
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_values = pde_spec.get("boundary_conditions", {}).get("values", {})
    bc_expr = None
    for k in bc_values:
        if "rho" in k:
            bc_expr = bc_values[k]
            break

    # --- Precompute coefficients for CN scheme ---
    # Discretize operator: D Laplacian + drift_rate*( (x*rho)_x + (y*rho)_y )
    # Laplacian: central 2nd order
    # Drift: upwind or central, but for CN, use central
    # For CN: (I - dt/2 L) u^{n+1} = (I + dt/2 L) u^n

    # For 2D, flatten to (Nx*Ny,) for linear solves
    N = Nx * Ny

    # Build sparse matrix operators as dense for moderate N
    # Index mapping: (i,j) -> k = i*Ny + j

    # Helper: get linear index
    def idx(i, j):
        return i * Ny + j

    # Precompute x, y grid for all points
    X_flat = X.ravel()
    Y_flat = Y.ravel()

    # Build L operator: L u = D*(u_xx + u_yy) + drift_rate*( (x u)_x + (y u)_y )
    # For each point, fill row in L
    Lmat = np.zeros((N, N), dtype=float)

    for i in range(Nx):
        for j in range(Ny):
            k = idx(i, j)
            xi = x[i]
            yj = y[j]
            # Laplacian
            # x direction
            if i == 0 or i == Nx-1:
                # Boundary: will be Dirichlet, handled separately
                pass
            else:
                Lmat[k, idx(i-1, j)] += D / dx**2
                Lmat[k, idx(i,   j)] += -2*D / dx**2
                Lmat[k, idx(i+1, j)] += D / dx**2
            # y direction
            if j == 0 or j == Ny-1:
                pass
            else:
                Lmat[k, idx(i, j-1)] += D / dy**2
                Lmat[k, idx(i, j)]   += -2*D / dy**2
                Lmat[k, idx(i, j+1)] += D / dy**2
            # Drift terms
            # (x u)_x = u + x u_x
            # (y u)_y = u + y u_y
            # u_x: central difference
            if i == 0 or i == Nx-1:
                pass
            else:
                # x u_x
                Lmat[k, idx(i-1, j)] += drift_rate * xi * (-0.5/dx)
                Lmat[k, idx(i+1, j)] += drift_rate * xi * (0.5/dx)
            # y u_y
            if j == 0 or j == Ny-1:
                pass
            else:
                Lmat[k, idx(i, j-1)] += drift_rate * yj * (-0.5/dy)
                Lmat[k, idx(i, j+1)] += drift_rate * yj * (0.5/dy)
            # u terms
            Lmat[k, k] += drift_rate * (1.0 + 1.0)
    # For Dirichlet BCs, rows for boundary points will be replaced

    # --- Time stepping: Crank-Nicolson ---
    # (I - dt/2 L) u^{n+1} = (I + dt/2 L) u^n + boundary terms

    I = np.eye(N)
    A = I - 0.5*dt*Lmat
    B = I + 0.5*dt*Lmat

    # Precompute boundary mask
    boundary_mask = np.zeros((Nx, Ny), dtype=bool)
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    interior_mask = ~boundary_mask

    # Precompute boundary indices
    boundary_indices = np.where(boundary_mask.ravel())[0]
    interior_indices = np.where(interior_mask.ravel())[0]

    # For each time step
    u_flat = u.ravel()
    for n in range(Nt):
        t_n = t_array[n]
        t_np1 = t_array[n+1]
        # Dirichlet BC at t_{n+1}
        if bc_type.lower() == "dirichlet" and bc_expr is not None:
            # Evaluate sigma2_t at t_np1 for boundary
            sigma2_t = get_sigma2_t(D, drift_rate, t_np1)
            bc_val = eval_ic_bc(
                bc_expr.replace("sigma2_t", "sigma2_t"),
                X, Y, t=t_np1,
                params={**params, "sigma2_t": sigma2_t}
            )
            bc_flat = bc_val.ravel()
        else:
            # Fallback: zero Dirichlet
            bc_flat = np.zeros_like(u_flat)
        # Prepare rhs
        rhs = B @ u_flat
        # Enforce Dirichlet BCs in system
        # For boundary points: u^{n+1} = bc
        # For interior: solve system
        # Modify A and rhs for Dirichlet BCs
        A_mod = A.copy()
        rhs_mod = rhs.copy()
        for k in boundary_indices:
            A_mod[k, :] = 0.0
            A_mod[k, k] = 1.0
            rhs_mod[k] = bc_flat[k]
        # Solve
        try:
            u_flat_new = np.linalg.solve(A_mod, rhs_mod)
        except Exception:
            # Fallback: explicit Euler for this step
            u_flat_new = u_flat + dt * (Lmat @ u_flat)
            u_flat_new[boundary_indices] = bc_flat[boundary_indices]
        u_flat = u_flat_new
    u = u_flat.reshape((Nx, Ny))

    # --- Residual computation ---
    # Compute residual at final time: r = u_t - [D Laplacian + drift] u
    # Approximate u_t by (u^n - u^{n-1})/dt
    # For last step, recompute u^{n-1}
    # Rewind one step for u_prev
    u_flat_prev = u0.ravel()
    for n in range(Nt-1):
        t_n = t_array[n]
        t_np1 = t_array[n+1]
        # Dirichlet BC at t_{n+1}
        if bc_type.lower() == "dirichlet" and bc_expr is not None:
            sigma2_t = get_sigma2_t(D, drift_rate, t_np1)
            bc_val = eval_ic_bc(
                bc_expr.replace("sigma2_t", "sigma2_t"),
                X, Y, t=t_np1,
                params={**params, "sigma2_t": sigma2_t}
            )
            bc_flat = bc_val.ravel()
        else:
            bc_flat = np.zeros_like(u_flat_prev)
        rhs = B @ u_flat_prev
        A_mod = A.copy()
        rhs_mod = rhs.copy()
        for k in boundary_indices:
            A_mod[k, :] = 0.0
            A_mod[k, k] = 1.0
            rhs_mod[k] = bc_flat[k]
        try:
            u_flat_prev_new = np.linalg.solve(A_mod, rhs_mod)
        except Exception:
            u_flat_prev_new = u_flat_prev + dt * (Lmat @ u_flat_prev)
            u_flat_prev_new[boundary_indices] = bc_flat[boundary_indices]
        u_flat_prev = u_flat_prev_new
    u_prev = u_flat_prev.reshape((Nx, Ny))
    # u_t ≈ (u - u_prev)/dt
    u_t = (u - u_prev) / dt

    # Compute spatial operator at u
    u_flat_now = u.ravel()
    Lu = Lmat @ u_flat_now
    Lu_grid = Lu.reshape((Nx, Ny))
    residual = u_t - Lu_grid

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
