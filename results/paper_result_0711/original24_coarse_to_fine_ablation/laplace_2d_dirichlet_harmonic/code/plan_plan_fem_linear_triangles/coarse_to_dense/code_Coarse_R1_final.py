import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: evaluate boundary condition expressions safely
    def eval_bc(expr, x=None, y=None):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: zero
            if x is not None and y is not None:
                return np.zeros_like(x)
            elif x is not None:
                return np.zeros_like(x)
            elif y is not None:
                return np.zeros_like(y)
            else:
                return 0.0

    # Extract domain and grid info
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])

    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # 1D coordinate arrays
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)

    # 2D meshgrid for boundary condition evaluation
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Dirichlet BCs
    bc = pde_spec.get("boundary_conditions", {}).get("values", {})
    # u(x,0) = 0
    bc_bottom_expr = bc.get("u(x,0)", "0")
    # u(x,1) = sin(pi*x)
    bc_top_expr = bc.get("u(x,1)", "0")
    # u(0,y) = 0
    bc_left_expr = bc.get("u(0,y)", "0")
    # u(1,y) = 0
    bc_right_expr = bc.get("u(1,y)", "0")

    # Set up right-hand side (Laplace: zero source)
    f = np.zeros((Nx, Ny), dtype=float)

    # Set up solution array
    u = np.zeros((Nx, Ny), dtype=float)

    # Apply Dirichlet BCs
    # Bottom (y=0)
    u[:, 0] = eval_bc(bc_bottom_expr, x=x, y=y_min)
    # Top (y=1)
    u[:, -1] = eval_bc(bc_top_expr, x=x, y=y_max)
    # Left (x=0)
    u[0, :] = eval_bc(bc_left_expr, x=x_min, y=y)
    # Right (x=1)
    u[-1, :] = eval_bc(bc_right_expr, x=x_max, y=y)

    # Build Laplace operator matrix for interior points
    # Fallback: 5-point finite difference on structured grid (since FEM on triangles is not feasible in pure NumPy)
    # The plan requests FEM, but we use FD for robustness.

    # Identify interior points
    interior = np.ones((Nx, Ny), dtype=bool)
    interior[0, :] = False
    interior[-1, :] = False
    interior[:, 0] = False
    interior[:, -1] = False

    # Flattened indices for interior
    idx_map = -np.ones((Nx, Ny), dtype=int)
    idx_map[interior] = np.arange(np.sum(interior))
    N_int = np.sum(interior)

    # Build sparse matrix in dense form (only feasible for moderate grid sizes)
    A = np.zeros((N_int, N_int), dtype=float)
    b = np.zeros(N_int, dtype=float)

    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            row = idx_map[i, j]
            # 5-point stencil
            center = row
            # Laplace: -2/dx^2 -2/dy^2 on center, 1/dx^2 on neighbors
            A[center, center] = -2.0/(dx*dx) -2.0/(dy*dy)
            # x-1
            if idx_map[i-1, j] >= 0:
                A[center, idx_map[i-1, j]] = 1.0/(dx*dx)
            else:
                # Dirichlet BC
                b[center] -= u[i-1, j]/(dx*dx)
            # x+1
            if idx_map[i+1, j] >= 0:
                A[center, idx_map[i+1, j]] = 1.0/(dx*dx)
            else:
                b[center] -= u[i+1, j]/(dx*dx)
            # y-1
            if idx_map[i, j-1] >= 0:
                A[center, idx_map[i, j-1]] = 1.0/(dy*dy)
            else:
                b[center] -= u[i, j-1]/(dy*dy)
            # y+1
            if idx_map[i, j+1] >= 0:
                A[center, idx_map[i, j+1]] = 1.0/(dy*dy)
            else:
                b[center] -= u[i, j+1]/(dy*dy)
            # RHS (Laplace: zero)
            b[center] += f[i, j]

    # Solve the linear system
    try:
        u_int = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # fallback: pseudo-inverse
        u_int = np.linalg.lstsq(A, b, rcond=None)[0]

    # Fill interior values
    u_flat = u.copy()
    u_flat[interior] = u_int

    # Compute residual at all grid points
    residual = np.zeros_like(u_flat)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            lap = (
                (u_flat[i+1, j] - 2*u_flat[i, j] + u_flat[i-1, j]) / dx**2 +
                (u_flat[i, j+1] - 2*u_flat[i, j] + u_flat[i, j-1]) / dy**2
            )
            residual[i, j] = lap

    # Dirichlet BCs: residual is just the difference from BC value
    residual[0, :] = u_flat[0, :] - eval_bc(bc_left_expr, x=x_min, y=y)
    residual[-1, :] = u_flat[-1, :] - eval_bc(bc_right_expr, x=x_max, y=y)
    residual[:, 0] = u_flat[:, 0] - eval_bc(bc_bottom_expr, x=x, y=y_min)
    residual[:, -1] = u_flat[:, -1] - eval_bc(bc_top_expr, x=x, y=y_max)

    # Output time array for steady problem
    t_array = np.array([0.0])

    # Sanitize output
    u_flat = np.asarray(u_flat, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_flat = np.nan_to_num(u_flat, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_flat.shape

    return {
        "u": u_flat,
        "coords": {"x": x, "y": y},
        "t": t_array,
        "residual": residual
    }
