import numpy as np

def solve_pde(pde_spec, plan):
    # Problem parameters
    k = float(pde_spec["parameters"]["k"])
    pi = np.pi
    dims = pde_spec["spatial_dimension"]
    varnames = pde_spec["spatial_variables"]
    bounds = [pde_spec["domain"]["bounds"][v] for v in varnames]
    N = 12  # grid points per dimension (adjustable for accuracy/memory)
    shape = tuple([N] * dims)
    h = [(b[1] - b[0]) / (N - 1) for b in bounds]
    xs = [np.linspace(b[0], b[1], N) for b in bounds]
    grids = np.meshgrid(*xs, indexing='ij')
    coords = {v: grids[i] for i, v in enumerate(varnames)}

    # Flattened grid for vectorized operations
    grid_points = np.stack([g.ravel() for g in grids], axis=-1)  # (num_pts, dims)

    # Build Laplacian operator in 5D with Dirichlet BCs
    # 1D second-difference matrix with Dirichlet BCs
    def lap1d(N, h):
        main = -2.0 * np.ones(N)
        off = np.ones(N - 1)
        A = np.diag(main) + np.diag(off, 1) + np.diag(off, -1)
        return A / (h * h)

    # Kronecker sum for 5D Laplacian
    L = None
    I = np.eye(N)
    for d in range(dims):
        ops = [I] * dims
        ops[d] = lap1d(N, h[d])
        kron = ops[0]
        for op in ops[1:]:
            kron = np.kron(kron, op)
        if L is None:
            L = kron
        else:
            L = L + kron

    # Dirichlet BCs: mask out boundary points
    # Find all indices in the full grid that are not on the boundary
    grid_indices = np.indices(shape).reshape(dims, -1).T  # (num_pts, dims)
    interior_mask = np.ones(grid_indices.shape[0], dtype=bool)
    for d in range(dims):
        interior_mask &= (grid_indices[:, d] != 0) & (grid_indices[:, d] != N - 1)
    interior_idx = np.where(interior_mask)[0]
    boundary_idx = np.where(~interior_mask)[0]

    # Build reduced Laplacian and right-hand side for interior points
    n_interior = interior_idx.size
    L_int = L[np.ix_(interior_idx, interior_idx)]

    # Forcing term f(x) at all points
    x1, x2, x3, x4, x5 = [g.ravel() for g in grids]
    u_exact = np.sin(pi * x1) * np.sin(pi * x2) * np.sin(pi * x3) * np.sin(pi * x4) * np.sin(pi * x5)
    f = (5 * pi ** 2 + k ** 2) * u_exact

    # For Dirichlet BCs, boundary values are zero, so no contribution to RHS
    f_int = f[interior_idx]

    # Helmholtz operator: -L + k^2*I
    A = -L_int + (k ** 2) * np.eye(n_interior)

    # Solve the linear system
    u_int = np.linalg.solve(A, f_int)

    # Assemble full solution array
    u = np.zeros(np.prod(shape))
    u[interior_idx] = u_int
    u = u.reshape(shape)

    # Compute residual at all points
    # For boundary points, residual is just u (should be zero)
    # For interior points, compute -Δu + k^2 u - f
    # Use finite differences for Laplacian
    residual = np.zeros_like(u)
    # Pad u for easy finite difference
    upad = np.pad(u, 1, mode='constant')
    slices = [slice(1, N + 1)] * dims
    for idx in np.ndindex(*shape):
        is_boundary = False
        for d in range(dims):
            if idx[d] == 0 or idx[d] == N - 1:
                is_boundary = True
                break
        if is_boundary:
            residual[idx] = u[idx]
        else:
            # Compute Laplacian at this point
            lap = 0.0
            pad_idx = tuple(i + 1 for i in idx)
            for d in range(dims):
                idx_p = list(pad_idx)
                idx_m = list(pad_idx)
                idx_p[d] += 1
                idx_m[d] -= 1
                lap += (upad[tuple(idx_p)] - 2 * upad[pad_idx] + upad[tuple(idx_m)]) / (h[d] ** 2)
            residual[idx] = -lap + k ** 2 * u[idx] - f[np.ravel_multi_index(idx, shape)]

    # Return results
    return {
        "u": u,
        "coords": coords,
        "residual": residual
    }
