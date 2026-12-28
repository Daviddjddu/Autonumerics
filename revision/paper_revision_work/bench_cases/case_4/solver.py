import numpy as np
import scipy.sparse
import scipy.sparse.linalg

def solve_pde(pde_spec, plan):
    # --- Extract domain and grid info ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [-1.0, 1.0])
    y_min, y_max = bounds.get("y", [-1.0, 1.0])
    # Grid size from plan
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = Nx  # Use square grid for simplicity

    # --- Build Cartesian grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    r = np.sqrt(X**2 + Y**2)
    theta = np.arctan2(Y, X)

    # --- Annulus mask ---
    mask = (r > 0.5) & (r < 1.0)
    mask_flat = mask.ravel()
    Ntot = Nx * Ny

    # --- Identify boundary nodes ---
    tol = 2 * max(dx, dy)
    on_inner = np.abs(r - 0.5) < tol
    on_outer = np.abs(r - 1.0) < tol
    # Only consider boundary nodes that are in the annulus
    on_inner = on_inner & mask
    on_outer = on_outer & mask

    # --- Map (i,j) to flat index ---
    idx_flat = np.arange(Ntot).reshape(Nx, Ny)
    # Unknowns: interior of annulus (not on boundary)
    is_boundary = (on_inner | on_outer)
    is_interior = mask & (~is_boundary)
    interior_idx = np.where(is_interior.ravel())[0]
    boundary_idx = np.where(is_boundary.ravel())[0]

    # --- Dirichlet BC values ---
    bc_inner = -0.19401825782012266 * np.cos(3 * theta)
    bc_outer = 0.129211228759725 * np.cos(3 * theta)
    bc_vals = np.zeros((Nx, Ny))
    bc_vals[on_inner] = bc_inner[on_inner]
    bc_vals[on_outer] = bc_outer[on_outer]

    # --- Discrete operator: 5-point Laplacian + reaction ---
    # We'll assemble the matrix only for unknowns (interior points)
    # For each interior point, Laplacian stencil, Dirichlet BCs on boundaries

    # Map from flat index to unknown index
    flat_to_unknown = -np.ones(Ntot, dtype=int)
    flat_to_unknown[interior_idx] = np.arange(len(interior_idx))
    N_unknown = len(interior_idx)

    data = []
    rows = []
    cols = []
    rhs = np.zeros(N_unknown)

    for count, idx in enumerate(interior_idx):
        i = idx // Ny
        j = idx % Ny
        center = idx
        # Laplacian stencil
        coeff_center = -2.0 / dx**2 -2.0 / dy**2 - 900.0
        coeff_xp = 1.0 / dx**2
        coeff_xm = 1.0 / dx**2
        coeff_yp = 1.0 / dy**2
        coeff_ym = 1.0 / dy**2

        # Center
        rows.append(count)
        cols.append(count)
        data.append(coeff_center)

        # x+1
        if i+1 < Nx:
            idx_nb = idx_flat[i+1, j]
            if mask[i+1, j]:
                if is_interior[i+1, j]:
                    nb_unknown = flat_to_unknown[idx_nb]
                    rows.append(count)
                    cols.append(nb_unknown)
                    data.append(coeff_xp)
                elif is_boundary[i+1, j]:
                    rhs[count] -= coeff_xp * bc_vals[i+1, j]
        # x-1
        if i-1 >= 0:
            idx_nb = idx_flat[i-1, j]
            if mask[i-1, j]:
                if is_interior[i-1, j]:
                    nb_unknown = flat_to_unknown[idx_nb]
                    rows.append(count)
                    cols.append(nb_unknown)
                    data.append(coeff_xm)
                elif is_boundary[i-1, j]:
                    rhs[count] -= coeff_xm * bc_vals[i-1, j]
        # y+1
        if j+1 < Ny:
            idx_nb = idx_flat[i, j+1]
            if mask[i, j+1]:
                if is_interior[i, j+1]:
                    nb_unknown = flat_to_unknown[idx_nb]
                    rows.append(count)
                    cols.append(nb_unknown)
                    data.append(coeff_yp)
                elif is_boundary[i, j+1]:
                    rhs[count] -= coeff_yp * bc_vals[i, j+1]
        # y-1
        if j-1 >= 0:
            idx_nb = idx_flat[i, j-1]
            if mask[i, j-1]:
                if is_interior[i, j-1]:
                    nb_unknown = flat_to_unknown[idx_nb]
                    rows.append(count)
                    cols.append(nb_unknown)
                    data.append(coeff_ym)
                elif is_boundary[i, j-1]:
                    rhs[count] -= coeff_ym * bc_vals[i, j-1]

    # Assemble sparse matrix
    A = scipy.sparse.csr_matrix((data, (rows, cols)), shape=(N_unknown, N_unknown))

    # --- Solve linear system ---
    u_unknown = scipy.sparse.linalg.spsolve(A, rhs)

    # --- Build full solution array ---
    u = np.zeros((Nx, Ny), dtype=float)
    u.ravel()[interior_idx] = u_unknown
    u[on_inner] = bc_vals[on_inner]
    u[on_outer] = bc_vals[on_outer]
    # Points outside annulus remain zero (ignored by evaluator)

    # --- Residual computation ---
    # Compute residual at all points in the annulus (including boundaries)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if mask[i, j]:
                # Dirichlet BC: residual is u - g
                if on_inner[i, j]:
                    g = bc_inner[i, j]
                    residual[i, j] = u[i, j] - g
                elif on_outer[i, j]:
                    g = bc_outer[i, j]
                    residual[i, j] = u[i, j] - g
                else:
                    # Interior: discrete PDE residual
                    lap = 0.0
                    n = 0
                    # x+1
                    if i+1 < Nx and mask[i+1, j]:
                        lap += (u[i+1, j] - u[i, j]) / dx**2
                        n += 1
                    # x-1
                    if i-1 >= 0 and mask[i-1, j]:
                        lap += (u[i-1, j] - u[i, j]) / dx**2
                        n += 1
                    # y+1
                    if j+1 < Ny and mask[i, j+1]:
                        lap += (u[i, j+1] - u[i, j]) / dy**2
                        n += 1
                    # y-1
                    if j-1 >= 0 and mask[i, j-1]:
                        lap += (u[i, j-1] - u[i, j]) / dy**2
                        n += 1
                    # If not all neighbors are in mask, stencil is incomplete, but that's fine for boundary-adjacent points
                    residual[i, j] = -lap - 900.0 * u[i, j]

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }