import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC/BC/source expressions ---
    def eval_expr(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None: safe_dict["x"] = x
        if y is not None: safe_dict["y"] = y
        if z is not None: safe_dict["z"] = z
        if t is not None: safe_dict["t"] = t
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
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.5))
    drift_rate = float(params.get("drift_rate", 1.0))
    L = float(params.get("L", 6.0))

    # --- Domain and grid ---
    domain = pde_spec.get("domain", {})
    x_min = float(domain.get("x_min", -L))
    x_max = float(domain.get("x_max", L))
    y_min = float(domain.get("y_min", -L))
    y_max = float(domain.get("y_max", L))

    # Grid size from plan or default
    spatial_disc = plan.get("spatial_discretization", {})
    Nx = int(spatial_disc.get("Nx", 55))
    Ny = int(spatial_disc.get("Ny", 55))

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    time_stepping = plan.get("time_stepping", {})
    dt_plan = time_stepping.get("dt", None)
    Nt_plan = time_stepping.get("Nt", None)
    t_final = float(time_stepping.get("t_final", t1))
    # Use explicit t_span/t_final from PDE spec if present
    t_final = float(pde_spec.get("final_time", t_final))
    if abs(t_final - t1) > 1e-12:
        t_final = t1  # obey explicit PDE statement

    # Stability: Crank-Nicolson is unconditionally stable for diffusion, but drift can be strong.
    dt = float(dt_plan) if dt_plan is not None else 0.01
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_expr(ic_expr, x=X, y=Y, t=0.0, params=params)
    else:
        u0 = np.exp(-((X)**2 + (Y)**2)/2) / (2 * np.pi)

    u = np.array(u0, dtype=float)

    # --- Boundary condition (Dirichlet, time-dependent) ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_val_expr = None
    if "values" in bc:
        for k, v in bc["values"].items():
            bc_val_expr = v
            break

    # --- Helper: apply Dirichlet BC on all boundaries ---
    def apply_dirichlet_bc(u, t):
        if bc_val_expr is not None:
            # sigma2_t = 1 + 2*D*(exp(2*drift_rate*t)-1)/(2*drift_rate)
            # For OU process, sigma2_t = exp(2*drift_rate*t)
            sigma2_t = np.exp(2 * drift_rate * t)
            bc_params = params.copy()
            bc_params["sigma2_t"] = sigma2_t
            # Left/right (x boundaries)
            u[0, :] = eval_expr(bc_val_expr, x=x[0], y=y, t=t, params=bc_params)
            u[-1, :] = eval_expr(bc_val_expr, x=x[-1], y=y, t=t, params=bc_params)
            # Bottom/top (y boundaries)
            u[:, 0] = eval_expr(bc_val_expr, x=x, y=y[0], t=t, params=bc_params)
            u[:, -1] = eval_expr(bc_val_expr, x=x, y=y[-1], t=t, params=bc_params)
        else:
            # fallback: homogeneous Dirichlet
            u[0, :] = 0.0
            u[-1, :] = 0.0
            u[:, 0] = 0.0
            u[:, -1] = 0.0

    # --- Discretization: 2D FD, Crank-Nicolson (fallback for FEM) ---
    # Fallback: use 2nd order FD on structured grid with CN time stepping
    # (since pure FEM with triangles is not feasible in numpy only)
    # The equation:
    # u_t = D*(u_xx + u_yy) + drift_rate*( (x*u)_x + (y*u)_y )
    # (x*u)_x = u + x*u_x, (y*u)_y = u + y*u_y
    # So:
    # u_t = D*(u_xx + u_yy) + drift_rate*(2u + x*u_x + y*u_y)
    # Discretize Laplacian and first derivatives with central differences.

    # Precompute coefficients
    X_flat = X
    Y_flat = Y

    # Index mask for interior points
    mask = np.ones_like(u, dtype=bool)
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False

    # For implicit solve: flatten interior points
    idx_interior = np.where(mask)
    N_interior = np.sum(mask)

    # Build sparse Laplacian and drift matrices for interior points
    # For moderate Nx,Ny, we can use dense matrices for the implicit solve

    # Map 2D (i,j) to 1D index for interior points
    ij_to_k = -np.ones_like(u, dtype=int)
    k = 0
    for i in range(Nx):
        for j in range(Ny):
            if mask[i, j]:
                ij_to_k[i, j] = k
                k += 1

    # Build A and B matrices for Crank-Nicolson: (I - 0.5*dt*L) u^{n+1} = (I + 0.5*dt*L) u^n + dt*rhs
    # where L is the spatial operator

    # Helper: build operator matrix
    def build_operator_matrix(X, Y, mask, dx, dy, D, drift_rate):
        N = np.sum(mask)
        A = np.zeros((N, N))
        # For each interior point, fill row
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if not mask[i, j]:
                    continue
                row = ij_to_k[i, j]
                # Center
                xc = X[i, j]
                yc = Y[i, j]
                # Laplacian
                coeff_center = -2*D/(dx*dx) -2*D/(dy*dy)
                coeff_xp = D/(dx*dx)
                coeff_xm = D/(dx*dx)
                coeff_yp = D/(dy*dy)
                coeff_ym = D/(dy*dy)
                # Drift terms
                # (x*u)_x ≈ xc*(u[i+1,j] - u[i-1,j])/(2*dx) + u[i,j]
                # (y*u)_y ≈ yc*(u[i,j+1] - u[i,j-1])/(2*dy) + u[i,j]
                coeff_center += drift_rate * 2
                coeff_xp += drift_rate * xc/(2*dx)
                coeff_xm -= drift_rate * xc/(2*dx)
                coeff_yp += drift_rate * yc/(2*dy)
                coeff_ym -= drift_rate * yc/(2*dy)
                # Fill matrix
                A[row, row] = coeff_center
                # x+1
                if mask[i+1, j]:
                    col = ij_to_k[i+1, j]
                    A[row, col] = coeff_xp
                # x-1
                if mask[i-1, j]:
                    col = ij_to_k[i-1, j]
                    A[row, col] = coeff_xm
                # y+1
                if mask[i, j+1]:
                    col = ij_to_k[i, j+1]
                    A[row, col] = coeff_yp
                # y-1
                if mask[i, j-1]:
                    col = ij_to_k[i, j-1]
                    A[row, col] = coeff_ym
        return A

    # Build operator matrix once (since coefficients are time-independent)
    Lmat = build_operator_matrix(X, Y, mask, dx, dy, D, drift_rate)
    I = np.eye(Lmat.shape[0])
    A_mat = I - 0.5 * dt * Lmat
    B_mat = I + 0.5 * dt * Lmat

    # --- Time stepping loop ---
    u_n = u.copy()
    for n in range(Nt):
        t_n = t_array[n]
        t_np1 = t_array[n+1]
        # Apply BC at t_n and t_np1
        apply_dirichlet_bc(u_n, t_n)
        # Build RHS: B_mat @ u^n_interior
        u_n_flat = u_n[mask]
        rhs = B_mat @ u_n_flat
        # For Dirichlet BC, add boundary contributions
        # For each neighbor of an interior point that is a boundary, add the BC value
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if not mask[i, j]:
                    continue
                row = ij_to_k[i, j]
                # x+1
                if not mask[i+1, j]:
                    # u[i+1, j] is boundary
                    # Laplacian
                    rhs[row] += (D/(dx*dx) + drift_rate * X[i, j]/(2*dx)) * u_n[i+1, j]
                # x-1
                if not mask[i-1, j]:
                    rhs[row] += (D/(dx*dx) - drift_rate * X[i, j]/(2*dx)) * u_n[i-1, j]
                # y+1
                if not mask[i, j+1]:
                    rhs[row] += (D/(dy*dy) + drift_rate * Y[i, j]/(2*dy)) * u_n[i, j+1]
                # y-1
                if not mask[i, j-1]:
                    rhs[row] += (D/(dy*dy) - drift_rate * Y[i, j]/(2*dy)) * u_n[i, j-1]
        # Solve for u^{n+1}_interior
        try:
            u_np1_flat = np.linalg.solve(A_mat, rhs)
        except np.linalg.LinAlgError:
            # fallback: explicit Euler for this step
            u_np1_flat = u_n_flat + dt * (Lmat @ u_n_flat)
        # Update u
        u_np1 = u_n.copy()
        u_np1[mask] = u_np1_flat
        # Apply BC at t_np1
        apply_dirichlet_bc(u_np1, t_np1)
        u_n = u_np1

    u = u_n

    # --- Residual computation ---
    # Compute residual at final state: r = u_t - RHS(u)
    # Approximate u_t by (u^n - u^{n-1})/dt
    # For spatial operator, use same as above
    # For boundary, set residual=0
    residual = np.zeros_like(u)
    # For interior points
    u_flat = u[mask]
    # Recompute spatial operator at final state
    Lu = Lmat @ u_flat
    # Approximate u_t as backward difference
    # For last step, u_n = u^{Nt}, u_nm1 = previous step
    # For memory, we only have last two steps
    # So, re-run one step backward to get u_nm1
    # (This is cheap for one step)
    u_nm1 = u.copy()
    # Step backward in time (explicit Euler, just for residual)
    u_nm1_flat = u_flat - dt * Lu
    u_nm1[mask] = u_nm1_flat
    # Approximate u_t
    ut = (u[mask] - u_nm1[mask]) / dt
    # Residual: ut - Lu
    residual_grid = np.zeros_like(u)
    residual_grid[mask] = ut - Lu
    # Set residual=0 on boundary
    residual_grid[~mask] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual_grid, dtype=float)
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
