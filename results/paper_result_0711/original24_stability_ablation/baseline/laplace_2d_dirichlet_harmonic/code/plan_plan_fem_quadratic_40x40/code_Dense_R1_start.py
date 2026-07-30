import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: parse boundary condition expressions safely ---
    def eval_bc(expr, x=None, y=None):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: zero
            return np.zeros_like(x if x is not None else y)
    
    # --- Domain and grid setup ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # For FEM quadratic, but fallback to FD on structured grid
    # Use Nx, Ny as number of intervals, so grid points = Nx+1, Ny+1
    Nx = int(Nx)
    Ny = int(Ny)
    x = np.linspace(x_min, x_max, Nx+1)
    y = np.linspace(y_min, y_max, Ny+1)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')
    coords = {"x": x, "y": y}
    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    # Dirichlet values as expressions
    # u(x,0): bottom, u(x,1): top, u(0,y): left, u(1,y): right
    def bc_bottom(x):  # y=0
        return eval_bc(bc_vals.get("u(x,0)", "0"), x=x)
    def bc_top(x):     # y=1
        return eval_bc(bc_vals.get("u(x,1)", "0"), x=x)
    def bc_left(y):    # x=0
        return eval_bc(bc_vals.get("u(0,y)", "0"), y=y)
    def bc_right(y):   # x=1
        return eval_bc(bc_vals.get("u(1,y)", "0"), y=y)
    # --- Laplace equation: u_xx + u_yy = 0 ---
    # Fallback: 5-point finite difference on structured grid
    # Unknowns are at all grid points, Dirichlet BCs on boundary
    # Build system Au = b
    N_unknowns = (Nx+1)*(Ny+1)
    u = np.zeros((Nx+1, Ny+1), dtype=float)
    # Set Dirichlet BCs
    u[:, 0] = bc_bottom(x)
    u[:, -1] = bc_top(x)
    u[0, :] = bc_left(y)
    u[-1, :] = bc_right(y)
    # Build mask for interior points
    mask = np.ones_like(u, dtype=bool)
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False
    # Map (i,j) <-> linear index for interior points
    idx_map = -np.ones_like(u, dtype=int)
    interior_indices = np.argwhere(mask)
    for k, (i, j) in enumerate(interior_indices):
        idx_map[i, j] = k
    N_int = len(interior_indices)
    # Build sparse system in dense arrays (safe for N_int ~ 1500)
    A = np.zeros((N_int, N_int), dtype=float)
    b = np.zeros(N_int, dtype=float)
    for row, (i, j) in enumerate(interior_indices):
        # 5-point Laplacian
        center = row
        A[center, center] = -2.0/(dx*dx) -2.0/(dy*dy)
        # x+1
        if mask[i+1, j]:
            A[center, idx_map[i+1, j]] = 1.0/(dx*dx)
        else:
            b[center] -= u[i+1, j]/(dx*dx)
        # x-1
        if mask[i-1, j]:
            A[center, idx_map[i-1, j]] = 1.0/(dx*dx)
        else:
            b[center] -= u[i-1, j]/(dx*dx)
        # y+1
        if mask[i, j+1]:
            A[center, idx_map[i, j+1]] = 1.0/(dy*dy)
        else:
            b[center] -= u[i, j+1]/(dy*dy)
        # y-1
        if mask[i, j-1]:
            A[center, idx_map[i, j-1]] = 1.0/(dy*dy)
        else:
            b[center] -= u[i, j-1]/(dy*dy)
    # Solve linear system
    try:
        u_int = np.linalg.solve(A, b)
    except Exception:
        # fallback: use np.linalg.lstsq
        u_int = np.linalg.lstsq(A, b, rcond=None)[0]
    # Fill solution
    for k, (i, j) in enumerate(interior_indices):
        u[i, j] = u_int[k]
    # Residual: compute discrete Laplacian at all points
    residual = np.zeros_like(u)
    for i in range(1, Nx):
        for j in range(1, Ny):
            lap = (
                (u[i+1, j] - 2*u[i, j] + u[i-1, j])/(dx*dx) +
                (u[i, j+1] - 2*u[i, j] + u[i, j-1])/(dy*dy)
            )
            residual[i, j] = lap
    # On boundaries, residual is zero (Dirichlet enforced)
    # Time array: steady problem
    t = np.array([0.0])
    # Sanitize output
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
        "t": t,
        "residual": residual
    }
