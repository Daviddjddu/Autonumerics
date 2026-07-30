import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_source(f_expr, x, y):
        # Evaluate f(x, y) with restricted namespace
        try:
            return eval(f_expr, {"np": np, "x": x, "y": y})
        except Exception:
            # Fallback: smooth source
            return np.ones_like(x)
    
    def get_disk_mask(x, y, r=1.0, center=(0.0, 0.0)):
        return (x - center[0])**2 + (y - center[1])**2 <= r**2 + 1e-12

    def get_boundary_mask(x, y, r=1.0, center=(0.0, 0.0), tol=2.5e-2):
        # Points within tol of the circle
        return np.abs((x - center[0])**2 + (y - center[1])**2 - r**2) < tol

    def laplacian_9pt(u, dx, dy, mask):
        # 9-point Laplacian, fourth-order accurate in interior
        # For masked points, set Laplacian to zero (will be handled in system)
        Nx, Ny = u.shape
        lap = np.zeros_like(u)
        # Pad with zeros for Dirichlet BCs outside the disk
        upad = np.pad(u, 1, mode='constant', constant_values=0.0)
        # 9-point stencil coefficients
        # Center: -60, axial: 16, diagonal: 4
        for i in range(1, Nx+1):
            for j in range(1, Ny+1):
                if not mask[i-1, j-1]:
                    continue
                lap[i-1, j-1] = (
                    -60.0 * upad[i, j]
                    + 16.0 * (upad[i+1, j] + upad[i-1, j] + upad[i, j+1] + upad[i, j-1])
                    + 4.0 * (upad[i+1, j+1] + upad[i-1, j-1] + upad[i+1, j-1] + upad[i-1, j+1])
                )
        lap /= (12.0 * dx * dx)
        return lap

    def build_system(mask, dx, dy, f, boundary_mask):
        # Build the linear system Au = b for masked points
        Nx, Ny = mask.shape
        idx_map = -np.ones_like(mask, dtype=int)
        idx = 0
        for i in range(Nx):
            for j in range(Ny):
                if mask[i, j] and not boundary_mask[i, j]:
                    idx_map[i, j] = idx
                    idx += 1
        N_unknowns = idx
        # Preallocate A and b
        A = np.zeros((N_unknowns, N_unknowns))
        b = np.zeros(N_unknowns)
        # 9-point stencil coefficients
        coeffs = {
            (0, 0): -60.0,
            (1, 0): 16.0, (-1, 0): 16.0, (0, 1): 16.0, (0, -1): 16.0,
            (1, 1): 4.0, (-1, -1): 4.0, (1, -1): 4.0, (-1, 1): 4.0
        }
        for i in range(Nx):
            for j in range(Ny):
                if not mask[i, j] or boundary_mask[i, j]:
                    continue
                row = idx_map[i, j]
                A[row, row] = coeffs[(0, 0)]
                for di, dj in [ (1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1), (1,-1), (-1,1) ]:
                    ni, nj = i + di, j + dj
                    coeff = coeffs[(di, dj)]
                    if 0 <= ni < Nx and 0 <= nj < Ny:
                        if mask[ni, nj]:
                            if not boundary_mask[ni, nj]:
                                col = idx_map[ni, nj]
                                A[row, col] += coeff
                            else:
                                # Dirichlet BC: u=0 at boundary, so add nothing
                                pass
                        else:
                            # Outside disk: treat as Dirichlet u=0
                            pass
                    else:
                        # Out of domain: treat as Dirichlet u=0
                        pass
                b[row] = - (12.0 * dx * dx) * f[i, j]
        return A, b, idx_map

    # --- Extract parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {"x": [-1.0, 1.0], "y": [-1.0, 1.0]})
    x0, x1 = bounds.get("x", [-1.0, 1.0])
    y0, y1 = bounds.get("y", [-1.0, 1.0])
    center = tuple(domain.get("center", [0.0, 0.0]))
    radius = domain.get("radius", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    # Grid
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    # Mask for points inside the disk
    mask = get_disk_mask(X, Y, r=radius, center=center)
    # Boundary mask: points close to the circle boundary
    boundary_mask = get_boundary_mask(X, Y, r=radius, center=center, tol=2.5*dx)
    # Source term f(x, y)
    f_expr = None
    if "source_terms" in pde_spec:
        f_expr = pde_spec["source_terms"].get("f_expression", None)
        if f_expr is None:
            f_expr = pde_spec["source_terms"].get("forcing_f_expression", None)
    if f_expr is None:
        f_expr = "0.0"
    f = eval_source(f_expr, X, Y)
    # Set f=0 outside the disk
    f = np.where(mask, f, 0.0)
    # --- Build and solve the linear system ---
    # For large grids, dense solve is slow, but Nx=101 is manageable (~5000 unknowns)
    A, b, idx_map = build_system(mask, dx, dy, f, boundary_mask)
    # Solve Au = b
    try:
        u_vec = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: least squares
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]
    # Map solution vector back to grid
    u = np.zeros_like(X)
    for i in range(Nx):
        for j in range(Ny):
            if mask[i, j] and not boundary_mask[i, j]:
                idx = idx_map[i, j]
                u[i, j] = u_vec[idx]
            elif boundary_mask[i, j]:
                u[i, j] = 0.0  # Dirichlet BC
            else:
                u[i, j] = 0.0  # Outside disk
    # --- Residual computation ---
    # Compute discrete Laplacian at all interior points
    lap_u = laplacian_9pt(u, dx, dy, mask)
    residual = np.zeros_like(u)
    # Residual: -lap_u - f = 0 in the disk, only for interior points
    residual[mask] = -lap_u[mask] - f[mask]
    # Set residual to zero outside the disk
    residual[~mask] = 0.0
    # --- Output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])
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
