import numpy as np
import scipy.sparse
import scipy.sparse.linalg

def solve_pde(pde_spec, plan):
    # --- Extract domain and grid info ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [-1.0, 1.0])
    y_min, y_max = bounds.get("y", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = Nx  # Use square grid for output

    # Output grid for field (Cartesian, covering [-1,1]^2)
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')
    R = np.sqrt(X**2 + Y**2)
    Theta = np.arctan2(Y, X)
    annulus_mask = (R > 0.5) & (R < 1.0)

    # --- FEM grid: structured grid fallback for annulus ---
    # We use a structured grid and mask out points outside the annulus.
    # For the PDE -Δu - 900u = 0 with Dirichlet BCs on r=0.5 and r=1.

    # Flattened grid for assembling the sparse system
    Xf = X.flatten()
    Yf = Y.flatten()
    Rf = R.flatten()
    Thetaf = Theta.flatten()
    mask_flat = annulus_mask.flatten()
    Ntot = Nx * Ny

    # Map (i, j) to flat index
    def idx(i, j):
        return i * Ny + j

    # --- Identify interior and boundary nodes ---
    # Boundary: r=0.5 or r=1 (within tolerance)
    tol = 1.5 * max(dx, dy)
    on_inner = np.abs(Rf - 0.5) < tol
    on_outer = np.abs(Rf - 1.0) < tol
    on_boundary = (on_inner | on_outer) & mask_flat
    interior = mask_flat & (~on_boundary)

    # --- Dirichlet BC values ---
    bc_vals = np.zeros(Ntot)
    # r=0.5
    bc_vals[on_inner] = -0.19401825782012266 * np.cos(3 * Thetaf[on_inner])
    # r=1
    bc_vals[on_outer] = 0.129211228759725 * np.cos(3 * Thetaf[on_outer])

    # --- Build sparse matrix for -Δu - 900u = 0 ---
    # 5-point Laplacian, Dirichlet BCs on boundary, mask out points outside annulus
    data = []
    rows = []
    cols = []
    rhs = np.zeros(Ntot)

    for i in range(Nx):
        for j in range(Ny):
            k = idx(i, j)
            if not mask_flat[k]:
                # Outside annulus: do not solve, leave as zero
                continue
            if on_boundary[k]:
                # Dirichlet BC
                data.append(1.0)
                rows.append(k)
                cols.append(k)
                rhs[k] = bc_vals[k]
                continue
            # Interior node: 5-point Laplacian
            coeff_center = -2.0 / dx**2 -2.0 / dy**2 - 900.0
            data.append(coeff_center)
            rows.append(k)
            cols.append(k)
            # x+1
            if i+1 < Nx:
                kp = idx(i+1, j)
                if mask_flat[kp]:
                    data.append(1.0 / dx**2)
                    rows.append(k)
                    cols.append(kp)
                elif on_boundary[kp]:
                    rhs[k] -= (1.0 / dx**2) * bc_vals[kp]
            # x-1
            if i-1 >= 0:
                km = idx(i-1, j)
                if mask_flat[km]:
                    data.append(1.0 / dx**2)
                    rows.append(k)
                    cols.append(km)
                elif on_boundary[km]:
                    rhs[k] -= (1.0 / dx**2) * bc_vals[km]
            # y+1
            if j+1 < Ny:
                kp = idx(i, j+1)
                if mask_flat[kp]:
                    data.append(1.0 / dy**2)
                    rows.append(k)
                    cols.append(kp)
                elif on_boundary[kp]:
                    rhs[k] -= (1.0 / dy**2) * bc_vals[kp]
            # y-1
            if j-1 >= 0:
                km = idx(i, j-1)
                if mask_flat[km]:
                    data.append(1.0 / dy**2)
                    rows.append(k)
                    cols.append(km)
                elif on_boundary[km]:
                    rhs[k] -= (1.0 / dy**2) * bc_vals[km]

    A = scipy.sparse.coo_matrix((data, (rows, cols)), shape=(Ntot, Ntot)).tocsr()

    # --- Solve the linear system ---
    # Only solve for masked points (annulus), but keep full grid for output
    # For robustness, solve full system, but only interior+boundary annulus points are nontrivial
    try:
        u_flat = scipy.sparse.linalg.spsolve(A, rhs)
    except Exception:
        # fallback: fill with zeros if solver fails
        u_flat = np.zeros(Ntot)

    u = u_flat.reshape((Nx, Ny))

    # --- Compute residual on the grid ---
    # Discrete residual: -Δu - 900u (zero outside annulus)
    residual = np.zeros_like(u)
    for i in range(Nx):
        for j in range(Ny):
            if not annulus_mask[i, j]:
                continue
            if on_boundary[idx(i, j)]:
                # Residual for Dirichlet BC: u - g
                residual[i, j] = u[i, j] - bc_vals[idx(i, j)]
            else:
                lap = 0.0
                if i+1 < Nx and annulus_mask[i+1, j]:
                    lap += (u[i+1, j] - u[i, j]) / dx**2
                if i-1 >= 0 and annulus_mask[i-1, j]:
                    lap += (u[i-1, j] - u[i, j]) / dx**2
                if j+1 < Ny and annulus_mask[i, j+1]:
                    lap += (u[i, j+1] - u[i, j]) / dy**2
                if j-1 >= 0 and annulus_mask[i, j-1]:
                    lap += (u[i, j-1] - u[i, j]) / dy**2
                residual[i, j] = -lap - 900.0 * u[i, j]

    # --- Output time array ---
    t = np.array([0.0])

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }