import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse grid size and domain ---
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    y_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("y", [-1.0, 1.0])
    x0, x1 = x_bounds
    y0, y1 = y_bounds
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Helper: Mask for L-shaped domain ---
    # Omega = (-1,1)^2 minus ([0,1] x [-1,0])
    mask = np.ones((Nx, Ny), dtype=bool)
    # Excluded region: x in [0,1], y in [-1,0]
    excl_x = pde_spec.get("domain", {}).get("excluded_region", {}).get("x", [0.0, 1.0])
    excl_y = pde_spec.get("domain", {}).get("excluded_region", {}).get("y", [-1.0, 0.0])
    excl_mask = (X >= excl_x[0]) & (X <= excl_x[1]) & (Y >= excl_y[0]) & (Y <= excl_y[1])
    mask[excl_mask] = False

    # --- Helper: Dirichlet boundary mask ---
    # Boundary: points on the edge of the domain or adjacent to excluded region
    boundary = np.zeros_like(mask, dtype=bool)
    # Physical boundary
    boundary[0, :] = True
    boundary[-1, :] = True
    boundary[:, 0] = True
    boundary[:, -1] = True
    # Boundary adjacent to excluded region
    for i in range(Nx):
        for j in range(Ny):
            if not mask[i, j]:
                continue
            # Check 4 neighbors
            for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                ni, nj = i+di, j+dj
                if 0 <= ni < Nx and 0 <= nj < Ny:
                    if not mask[ni, nj]:
                        boundary[i, j] = True
    # Also, points inside the domain but adjacent to the excluded region are boundary

    # --- Helper: Dirichlet BC values ---
    # The BC is given as u = r^{2/3} * sin((2/3)*theta)
    # where r = sqrt(x^2 + y^2), theta = arctan2(y, x)
    # theta in [0, 3*pi/2]
    def eval_dirichlet_bc(X, Y):
        r = np.sqrt(X**2 + Y**2)
        theta = np.arctan2(Y, X)
        # Map theta to [0, 2*pi], then clip to [0, 3*pi/2]
        theta = np.where(theta < 0, theta + 2*np.pi, theta)
        theta = np.clip(theta, 0, 1.5 * np.pi)
        return r**(2/3) * np.sin((2/3)*theta)
    u_bc = eval_dirichlet_bc(X, Y)

    # --- Initial guess for u ---
    u = np.zeros((Nx, Ny), dtype=float)
    # Set Dirichlet BCs
    u[boundary] = u_bc[boundary]
    # For points outside the domain, set to 0 (will not be updated)
    u[~mask] = 0.0

    # --- Build Laplace operator with 5-point stencil ---
    # We'll use a simple Jacobi iteration for robustness.
    max_iter = 10000
    tol = 1e-8
    # Precompute coefficients
    dx2 = dx*dx
    dy2 = dy*dy
    denom = 2*(1/dx2 + 1/dy2)
    # For Jacobi, need a buffer
    u_new = u.copy()

    # --- Iterative solver (Jacobi) ---
    for it in range(max_iter):
        u_old = u.copy()
        # Update only interior, non-boundary, non-excluded points
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if not mask[i, j] or boundary[i, j]:
                    continue
                # Only use neighbors that are inside the domain
                s = 0.0
                w = 0.0
                # Left
                if mask[i-1, j]:
                    s += u[i-1, j]/dx2
                    w += 1/dx2
                else:
                    # Dirichlet BC at ghost: use BC value
                    s += u_bc[i-1, j]/dx2
                    w += 1/dx2
                # Right
                if mask[i+1, j]:
                    s += u[i+1, j]/dx2
                    w += 1/dx2
                else:
                    s += u_bc[i+1, j]/dx2
                    w += 1/dx2
                # Down
                if mask[i, j-1]:
                    s += u[i, j-1]/dy2
                    w += 1/dy2
                else:
                    s += u_bc[i, j-1]/dy2
                    w += 1/dy2
                # Up
                if mask[i, j+1]:
                    s += u[i, j+1]/dy2
                    w += 1/dy2
                else:
                    s += u_bc[i, j+1]/dy2
                    w += 1/dy2
                u_new[i, j] = s / w
        # Enforce Dirichlet BCs
        u_new[boundary] = u_bc[boundary]
        u_new[~mask] = 0.0
        # Check convergence (only on interior, non-boundary, non-excluded)
        diff = np.abs(u_new - u)
        if np.nanmax(diff[mask & (~boundary)]) < tol:
            u = u_new.copy()
            break
        u, u_new = u_new, u  # swap
    else:
        # If not converged, just use last iterate
        pass

    # --- Residual computation ---
    # Compute discrete Laplacian at each point in the domain
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if not mask[i, j]:
                continue
            # Use 5-point stencil, with Dirichlet BCs at ghost/excluded
            center = u[i, j]
            left = u[i-1, j] if mask[i-1, j] else u_bc[i-1, j]
            right = u[i+1, j] if mask[i+1, j] else u_bc[i+1, j]
            down = u[i, j-1] if mask[i, j-1] else u_bc[i, j-1]
            up = u[i, j+1] if mask[i, j+1] else u_bc[i, j+1]
            lap = (left - 2*center + right)/dx2 + (down - 2*center + up)/dy2
            residual[i, j] = -lap  # -Delta u = 0
    # For boundary and excluded, set residual to 0
    residual[~mask] = 0.0
    residual[boundary] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
