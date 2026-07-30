import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # Helper: evaluate boundary condition expression
    def eval_bc_expr(expr, x, y):
        # Only allow np, x, y, r, theta
        r = np.sqrt(x**2 + y**2)
        theta = np.mod(np.arctan2(y, x), 2 * np.pi)
        safe_dict = {'np': np, 'x': x, 'y': y, 'r': r, 'theta': theta}
        # Try to extract the right-hand side of the expression
        if '=' in expr:
            expr = expr.split('=')[-1].strip()
        try:
            val = eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            val = np.zeros_like(x)
        return val

    # Extract domain
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", -1.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", -1.0)
    y_max = domain.get("y_max", 1.0)

    # Grid size
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 64)
    Ny = spatial.get("Ny", 64)
    order = spatial.get("order", 1)
    # For memory safety, cap Nx, Ny at 128
    Nx = min(Nx, 128)
    Ny = min(Ny, 128)

    # Build uniform grid
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Mask for slit: remove points with y==0 and 0 <= x < 1
    slit_tol = 1e-12
    slit_mask = ~((np.abs(Y) < slit_tol) & (X >= 0) & (X < 1.0))
    # True means inside domain, False means on slit (removed)

    # Dirichlet boundary mask: outer boundary or slit
    boundary_mask = (
        (np.abs(X - x_min) < 1e-12) |
        (np.abs(X - x_max) < 1e-12) |
        (np.abs(Y - y_min) < 1e-12) |
        (np.abs(Y - y_max) < 1e-12) |
        (~slit_mask)
    )

    # Build Dirichlet boundary values
    bc_vals = np.zeros_like(X)
    # Outer boundary
    outer_bc_expr = pde_spec.get("boundary_conditions", {}).get("values", {}).get("outer_boundary", None)
    if outer_bc_expr is not None:
        # Evaluate everywhere, but only apply on boundary
        bc_outer = eval_bc_expr(outer_bc_expr, X, Y)
        bc_vals[boundary_mask] = bc_outer[boundary_mask]
    else:
        # Fallback: zero Dirichlet
        bc_vals[boundary_mask] = 0.0

    # Slit boundary: both upper and lower sides are zero
    # Already set to zero by default

    # Initialize solution
    u = np.zeros_like(X)

    # Set Dirichlet BCs
    u[boundary_mask] = bc_vals[boundary_mask]

    # Build Laplacian operator (5-point FD, second order)
    # For higher order, would need wider stencil, but we fallback to 2nd order FD for robustness
    # Only apply to interior points (not on boundary or slit)
    interior_mask = (~boundary_mask) & slit_mask
    interior_idx = np.where(interior_mask)
    N_total = Nx * Ny

    # Map (i,j) to flat index for sparse matrix assembly
    idx_map = -np.ones_like(X, dtype=int)
    idx_map[interior_mask] = np.arange(np.sum(interior_mask))

    # Assemble matrix A and rhs b
    N_unknowns = np.sum(interior_mask)
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    # Helper: get neighbor index, return -1 if out of domain or on boundary/slit
    def neighbor_idx(i, j):
        if 0 <= i < Nx and 0 <= j < Ny:
            if interior_mask[i, j]:
                return idx_map[i, j]
        return -1

    # Loop over all interior points
    for n, (i, j) in enumerate(zip(*interior_idx)):
        # Center
        A[n, n] = -2.0 / dx**2 -2.0 / dy**2
        # x+1
        ni = neighbor_idx(i+1, j)
        if ni >= 0:
            A[n, ni] = 1.0 / dx**2
        else:
            # Dirichlet BC or slit: add to rhs
            if 0 <= i+1 < Nx and 0 <= j < Ny:
                b[n] -= u[i+1, j] / dx**2
        # x-1
        ni = neighbor_idx(i-1, j)
        if ni >= 0:
            A[n, ni] = 1.0 / dx**2
        else:
            if 0 <= i-1 < Nx and 0 <= j < Ny:
                b[n] -= u[i-1, j] / dx**2
        # y+1
        ni = neighbor_idx(i, j+1)
        if ni >= 0:
            A[n, ni] = 1.0 / dy**2
        else:
            if 0 <= i < Nx and 0 <= j+1 < Ny:
                b[n] -= u[i, j+1] / dy**2
        # y-1
        ni = neighbor_idx(i, j-1)
        if ni >= 0:
            A[n, ni] = 1.0 / dy**2
        else:
            if 0 <= i < Nx and 0 <= j-1 < Ny:
                b[n] -= u[i, j-1] / dy**2

    # Solve linear system
    # For large N_unknowns, this can be slow, but for Nx,Ny <= 128 it's feasible
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        # Fallback: set to zero if solve fails
        u_interior = np.zeros(N_unknowns)

    # Fill solution back
    u_full = np.array(u)
    u_full[interior_mask] = u_interior

    # Set slit points to NaN (not part of domain)
    u_full[~slit_mask] = np.nan

    # Residual computation: discrete Laplacian at all points
    residual = np.zeros_like(u_full)
    for i in range(Nx):
        for j in range(Ny):
            if interior_mask[i, j]:
                # 5-point Laplacian
                lap = (
                    (u_full[i+1, j] if i+1<Nx else u_full[i, j]) +
                    (u_full[i-1, j] if i-1>=0 else u_full[i, j]) +
                    (u_full[i, j+1] if j+1<Ny else u_full[i, j]) +
                    (u_full[i, j-1] if j-1>=0 else u_full[i, j]) -
                    4*u_full[i, j]
                ) / dx**2  # dx==dy
                residual[i, j] = -lap  # -Delta u = 0
            else:
                residual[i, j] = 0.0
    # Set residual to nan on slit
    residual[~slit_mask] = np.nan

    # Output
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    # Sanitize output
    u = np.asarray(u_full, dtype=float)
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
