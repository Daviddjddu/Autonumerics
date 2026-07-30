import numpy as np

def solve_pde(pde_spec, plan):
    # Problem parameters
    k = float(pde_spec["parameters"]["k"])
    pi = np.pi
    dims = pde_spec["spatial_dimension"]
    varnames = pde_spec["spatial_variables"]
    bounds = [pde_spec["domain"]["bounds"][v] for v in varnames]
    N = 12  # grid points per dimension (adjustable for accuracy/memory)
    h = [(b[1] - b[0]) / (N - 1) for b in bounds]
    grids = [np.linspace(b[0], b[1], N) for b in bounds]
    mesh = np.meshgrid(*grids, indexing='ij')
    coords = {v: mesh[i] for i, v in enumerate(varnames)}
    shape = mesh[0].shape

    # Flattened grid for vectorized operations
    grid_pts = np.stack([m.ravel() for m in mesh], axis=-1)  # (num_pts, dims)

    # Helper: multi-index to flat index
    def idx(i1, i2, i3, i4, i5):
        return np.ravel_multi_index((i1, i2, i3, i4, i5), shape)

    # Build Laplacian operator in 5D with Dirichlet BCs
    num_pts = np.prod(shape)
    A = np.zeros((num_pts, num_pts))
    b = np.zeros(num_pts)

    # Precompute sin(pi*x) product for f and exact u
    sin_prod = np.prod([np.sin(pi * grid_pts[:, d]) for d in range(dims)], axis=0)
    f_vec = (5 * pi ** 2 + k ** 2) * sin_prod

    # Loop over all grid points
    for i1 in range(N):
        for i2 in range(N):
            for i3 in range(N):
                for i4 in range(N):
                    for i5 in range(N):
                        idx_flat = idx(i1, i2, i3, i4, i5)
                        # Boundary: Dirichlet u=0
                        if (i1 == 0 or i1 == N-1 or
                            i2 == 0 or i2 == N-1 or
                            i3 == 0 or i3 == N-1 or
                            i4 == 0 or i4 == N-1 or
                            i5 == 0 or i5 == N-1):
                            A[idx_flat, idx_flat] = 1.0
                            b[idx_flat] = 0.0
                        else:
                            # Interior: 5D Laplacian + k^2 u
                            A[idx_flat, idx_flat] = 0.0
                            for d, (ii, h_d) in enumerate(zip([i1, i2, i3, i4, i5], h)):
                                # central difference: -u_{xx} ~ -(u_{i+1} - 2u_i + u_{i-1})/h^2
                                idxs = [i1, i2, i3, i4, i5]
                                idxs[d] = ii - 1
                                A[idx_flat, idx(*idxs)] += -1.0 / h_d ** 2
                                idxs[d] = ii
                                A[idx_flat, idx(*idxs)] += 2.0 / h_d ** 2
                                idxs[d] = ii + 1
                                A[idx_flat, idx(*idxs)] += -1.0 / h_d ** 2
                            A[idx_flat, idx_flat] += k ** 2
                            b[idx_flat] = f_vec[idx_flat]

    # Solve linear system
    u_vec = np.linalg.solve(A, b)
    u = u_vec.reshape(shape)

    # Compute residual: -Δu + k^2 u - f
    residual = np.zeros_like(u)
    # For interior points only
    for i1 in range(1, N-1):
        for i2 in range(1, N-1):
            for i3 in range(1, N-1):
                for i4 in range(1, N-1):
                    for i5 in range(1, N-1):
                        lap = 0.0
                        for d, (ii, h_d) in enumerate(zip([i1, i2, i3, i4, i5], h)):
                            idxs = [i1, i2, i3, i4, i5]
                            idxs[d] = ii - 1
                            u_minus = u[tuple(idxs)]
                            idxs[d] = ii + 1
                            u_plus = u[tuple(idxs)]
                            idxs[d] = ii
                            u_c = u[tuple(idxs)]
                            lap += (u_minus - 2 * u_c + u_plus) / h_d ** 2
                        x1 = grids[0][i1]
                        x2 = grids[1][i2]
                        x3 = grids[2][i3]
                        x4 = grids[3][i4]
                        x5 = grids[4][i5]
                        f_val = (5 * pi ** 2 + k ** 2) * (
                            np.sin(pi * x1) * np.sin(pi * x2) * np.sin(pi * x3) * np.sin(pi * x4) * np.sin(pi * x5)
                        )
                        residual[i1, i2, i3, i4, i5] = -lap + k ** 2 * u[i1, i2, i3, i4, i5] - f_val
    # Boundary residuals: set to zero (since u=0 and f=0 there)
    # Already zero by initialization

    return {
        "u": u,
        "coords": coords,
        "residual": residual
    }
