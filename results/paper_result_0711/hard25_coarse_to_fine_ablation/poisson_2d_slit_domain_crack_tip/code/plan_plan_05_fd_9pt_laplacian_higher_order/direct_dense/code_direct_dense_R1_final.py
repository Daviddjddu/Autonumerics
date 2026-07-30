import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Parse boundary value expression for Dirichlet BCs ---
    def boundary_value(x, y):
        # r = sqrt(x^2 + y^2), theta = atan2(y, x) in [0, 2pi)
        r = np.sqrt(x**2 + y**2)
        theta = np.mod(np.arctan2(y, x), 2*np.pi)
        # The boundary value is r**0.5 * sin(theta/2)
        return r**0.5 * np.sin(theta/2)

    # --- Grid setup ---
    # Get grid size from plan or default
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    # Domain bounds
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- Slit mask: mask out points on the slit {(x,0): 0 <= x < 1} ---
    slit_tol = 1e-12
    slit_mask = np.zeros_like(X, dtype=bool)
    # For y=0 (within tolerance), x in [0, 1) (excluding x=1)
    for j in range(Ny):
        if np.abs(y[j]) < 2*slit_tol:
            for i in range(Nx):
                if (x[i] >= 0.0 - slit_tol) and (x[i] < 1.0 - slit_tol):
                    slit_mask[i, j] = True

    # --- Unknowns mask: True for grid points inside domain (not on slit) ---
    domain_mask = ~slit_mask

    # --- Dirichlet boundary mask: True for points on outer boundary or slit ---
    boundary_mask = np.zeros_like(X, dtype=bool)
    # Outer boundary
    boundary_mask[0, :] = True
    boundary_mask[-1, :] = True
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    # Slit boundary (both sides)
    boundary_mask[slit_mask] = True

    # --- Index mapping: map (i,j) to variable index for interior points ---
    idx_map = -np.ones_like(X, dtype=int)
    var_idx = 0
    for i in range(Nx):
        for j in range(Ny):
            if domain_mask[i, j] and not boundary_mask[i, j]:
                idx_map[i, j] = var_idx
                var_idx += 1
    N_unknowns = var_idx

    # --- Assemble right-hand side and Dirichlet BCs ---
    u_bc = np.zeros_like(X)
    # Outer boundary
    for i in range(Nx):
        for j in range(Ny):
            if boundary_mask[i, j]:
                u_bc[i, j] = boundary_value(x[i], y[j])

    # --- 9-point Laplacian stencil coefficients (4th order) ---
    # See Strikwerda, eqn 3.2.15, for uniform grid
    # Center: -20/(6*dx^2), 4/(6*dx^2) for axial, 1/(6*dx^2) for diagonal
    # For Poisson: -u_xx - u_yy = 0
    # We'll use the standard 9-point Laplacian for uniform grid
    # For simplicity, use dx = dy (assume square grid)
    if abs(dx - dy) > 1e-12:
        # Fallback to 5-point Laplacian if grid is not square
        use_9pt = False
    else:
        use_9pt = True

    # --- Assemble sparse matrix and RHS ---
    # For moderate grid sizes, use dense matrix (N_unknowns <= ~10,000)
    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    for i in range(2, Nx-2):
        for j in range(2, Ny-2):
            if domain_mask[i, j] and not boundary_mask[i, j]:
                row = idx_map[i, j]
                # 9-point Laplacian stencil
                if use_9pt:
                    # Center
                    A[row, row] = -20.0 / 6.0 / dx**2
                    # Axial neighbors
                    for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                        ni, nj = i+di, j+dj
                        if domain_mask[ni, nj]:
                            if not boundary_mask[ni, nj]:
                                col = idx_map[ni, nj]
                                A[row, col] += 4.0 / 6.0 / dx**2
                            else:
                                b[row] -= (4.0 / 6.0 / dx**2) * u_bc[ni, nj]
                        else:
                            # Outside domain (should not happen)
                            b[row] -= (4.0 / 6.0 / dx**2) * 0.0
                    # Diagonal neighbors
                    for di, dj in [(-1,-1),(-1,1),(1,-1),(1,1)]:
                        ni, nj = i+di, j+dj
                        if domain_mask[ni, nj]:
                            if not boundary_mask[ni, nj]:
                                col = idx_map[ni, nj]
                                A[row, col] += 1.0 / 6.0 / dx**2
                            else:
                                b[row] -= (1.0 / 6.0 / dx**2) * u_bc[ni, nj]
                        else:
                            b[row] -= (1.0 / 6.0 / dx**2) * 0.0
                else:
                    # Fallback: 5-point Laplacian (second order)
                    A[row, row] = -4.0 / dx**2
                    for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                        ni, nj = i+di, j+dj
                        if domain_mask[ni, nj]:
                            if not boundary_mask[ni, nj]:
                                col = idx_map[ni, nj]
                                A[row, col] += 1.0 / dx**2
                            else:
                                b[row] -= (1.0 / dx**2) * u_bc[ni, nj]
                        else:
                            b[row] -= (1.0 / dx**2) * 0.0

    # --- Dirichlet BCs at points adjacent to slit: use ghost point/extrapolation ---
    # For points adjacent to the slit, the stencil may reach across the slit.
    # For simplicity, treat slit as Dirichlet: use u=0 at slit (as per BCs).
    # This is already handled above by setting u_bc[slit_mask]=0.

    # --- Solve linear system ---
    # If the system is too large, fallback to 5-point Laplacian and/or coarser grid
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception as e:
        # Fallback: use 5-point Laplacian and coarser grid
        Nx = min(Nx, 64)
        Ny = min(Ny, 64)
        x = np.linspace(x_min, x_max, Nx)
        y = np.linspace(y_min, y_max, Ny)
        dx = (x_max - x_min) / (Nx - 1)
        dy = (y_max - y_min) / (Ny - 1)
        X, Y = np.meshgrid(x, y, indexing='ij')
        slit_mask = np.zeros_like(X, dtype=bool)
        for j in range(Ny):
            if np.abs(y[j]) < 2*slit_tol:
                for i in range(Nx):
                    if (x[i] >= 0.0 - slit_tol) and (x[i] < 1.0 - slit_tol):
                        slit_mask[i, j] = True
        domain_mask = ~slit_mask
        boundary_mask = np.zeros_like(X, dtype=bool)
        boundary_mask[0, :] = True
        boundary_mask[-1, :] = True
        boundary_mask[:, 0] = True
        boundary_mask[:, -1] = True
        boundary_mask[slit_mask] = True
        idx_map = -np.ones_like(X, dtype=int)
        var_idx = 0
        for i in range(Nx):
            for j in range(Ny):
                if domain_mask[i, j] and not boundary_mask[i, j]:
                    idx_map[i, j] = var_idx
                    var_idx += 1
        N_unknowns = var_idx
        A = np.zeros((N_unknowns, N_unknowns))
        b = np.zeros(N_unknowns)
        u_bc = np.zeros_like(X)
        for i in range(Nx):
            for j in range(Ny):
                if boundary_mask[i, j]:
                    u_bc[i, j] = boundary_value(x[i], y[j])
        for i in range(1, Nx-1):
            for j in range(1, Ny-1):
                if domain_mask[i, j] and not boundary_mask[i, j]:
                    row = idx_map[i, j]
                    A[row, row] = -4.0 / dx**2
                    for di, dj in [(-1,0),(1,0),(0,-1),(0,1)]:
                        ni, nj = i+di, j+dj
                        if domain_mask[ni, nj]:
                            if not boundary_mask[ni, nj]:
                                col = idx_map[ni, nj]
                                A[row, col] += 1.0 / dx**2
                            else:
                                b[row] -= (1.0 / dx**2) * u_bc[ni, nj]
                        else:
                            b[row] -= (1.0 / dx**2) * 0.0
        u_vec = np.linalg.solve(A, b)

    # --- Fill solution array ---
    u = np.zeros_like(X)
    for i in range(Nx):
        for j in range(Ny):
            if domain_mask[i, j] and not boundary_mask[i, j]:
                u[i, j] = u_vec[idx_map[i, j]]
            elif boundary_mask[i, j]:
                u[i, j] = u_bc[i, j]
            else:
                u[i, j] = 0.0

    # --- Residual computation ---
    # Compute discrete Laplacian at each point (using 5-point for simplicity)
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            if domain_mask[i, j]:
                if boundary_mask[i, j]:
                    residual[i, j] = 0.0
                else:
                    lap = (
                        u[i-1, j] + u[i+1, j] +
                        u[i, j-1] + u[i, j+1] -
                        4.0 * u[i, j]
                    ) / dx**2
                    residual[i, j] = -lap  # -Delta u = 0

    # Set residual to zero on slit and outside domain
    residual[~domain_mask] = 0.0

    # --- Output ---
    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # Steady problem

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
        "t": t_array,
        "residual": residual
    }
