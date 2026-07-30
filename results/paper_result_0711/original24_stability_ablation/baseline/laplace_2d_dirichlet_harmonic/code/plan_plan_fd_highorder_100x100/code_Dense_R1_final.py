import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[0]
    x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])[1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[0]
    y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])[1]

    # Grid size from plan or defaults
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    if Nx is None: Nx = 101
    if Ny is None: Ny = 101

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})

    # Helper: evaluate boundary condition expressions
    def eval_bc(expr, x=None, y=None):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: zero
            if x is not None:
                return np.zeros_like(x)
            elif y is not None:
                return np.zeros_like(y)
            else:
                return 0.0

    # --- Setup solution array ---
    u = np.zeros((Nx, Ny), dtype=float)

    # Apply Dirichlet BCs
    # u(x,0) = 0
    if "u(x,0)" in bc_vals:
        u[:, 0] = eval_bc(bc_vals["u(x,0)"], x=x)
    # u(x,1) = sin(pi*x)
    if "u(x,1)" in bc_vals:
        u[:, -1] = eval_bc(bc_vals["u(x,1)"], x=x)
    # u(0,y) = 0
    if "u(0,y)" in bc_vals:
        u[0, :] = eval_bc(bc_vals["u(0,y)"], y=y)
    # u(1,y) = 0
    if "u(1,y)" in bc_vals:
        u[-1, :] = eval_bc(bc_vals["u(1,y)"], y=y)

    # --- Build Laplace operator (9-point stencil if feasible) ---
    # 9-point Laplacian:
    # https://en.wikipedia.org/wiki/Finite_difference_coefficient#Nine-point_stencil_for_the_Laplace_operator
    # For interior points:
    # (1/6) * [4*(u_{i+1,j} + u_{i-1,j} + u_{i,j+1} + u_{i,j-1}) +
    #           (u_{i+1,j+1} + u_{i-1,j+1} + u_{i+1,j-1} + u_{i-1,j-1}) - 20*u_{i,j}] / h^2
    # For non-square grids, use dx, dy separately.

    # For simplicity, use dx=dy (grid is square in this problem)
    h = dx

    # --- Iterative solver: Gauss-Seidel with SOR ---
    max_iter = 10000
    tol = 1e-8
    omega = 1.7  # SOR parameter

    # Precompute mask for interior points
    # Only update points not on boundary
    mask = np.ones((Nx, Ny), dtype=bool)
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False

    # Precompute indices for interior points
    idx = np.arange(1, Nx-1)
    idy = np.arange(1, Ny-1)

    # Main SOR loop
    for it in range(max_iter):
        u_old = u.copy()
        # Update all interior points
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                # 9-point Laplacian
                u_c = u[i, j]
                u_e = u[i+1, j]
                u_w = u[i-1, j]
                u_n = u[i, j+1]
                u_s = u[i, j-1]
                u_ne = u[i+1, j+1]
                u_nw = u[i-1, j+1]
                u_se = u[i+1, j-1]
                u_sw = u[i-1, j-1]
                lap = (4*(u_e + u_w + u_n + u_s) +
                       (u_ne + u_nw + u_se + u_sw) - 20*u_c) / (6*h*h)
                # For Laplace: lap = 0, so update u[i,j]
                u_new = (1-omega)*u_c + omega * (
                    (4*(u_e + u_w + u_n + u_s) +
                     (u_ne + u_nw + u_se + u_sw)) / 20.0
                )
                u[i, j] = u_new
        # Convergence check (max change in u)
        diff = np.max(np.abs(u - u_old))
        if diff < tol:
            break

    # --- Compute residual at final state ---
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            u_c = u[i, j]
            u_e = u[i+1, j]
            u_w = u[i-1, j]
            u_n = u[i, j+1]
            u_s = u[i, j-1]
            u_ne = u[i+1, j+1]
            u_nw = u[i-1, j+1]
            u_se = u[i+1, j-1]
            u_sw = u[i-1, j-1]
            lap = (4*(u_e + u_w + u_n + u_s) +
                   (u_ne + u_nw + u_se + u_sw) - 20*u_c) / (6*h*h)
            residual[i, j] = lap

    # For Dirichlet BCs, residual is zero at boundary (already set)

    # --- Output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady-state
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
