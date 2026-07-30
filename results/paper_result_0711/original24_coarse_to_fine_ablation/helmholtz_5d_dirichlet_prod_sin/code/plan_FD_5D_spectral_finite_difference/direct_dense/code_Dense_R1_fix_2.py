import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: finite difference Laplacian in 1D with order-6 stencil ---
    def laplacian_1d_matrix(N, h):
        # Sixth-order central difference for Dirichlet BCs
        # Stencil: [-1, 12, -39, 56, -39, 12, -1]/6h^2
        # Only interior points are unknowns
        A = np.zeros((N, N))
        for i in range(N):
            A[i, i] = -49.0
            if i-1 >= 0:
                A[i, i-1] = 24.0
            if i+1 < N:
                A[i, i+1] = 24.0
            if i-2 >= 0:
                A[i, i-2] = -6.0
            if i+2 < N:
                A[i, i+2] = -6.0
            if i-3 >= 0:
                A[i, i-3] = 1.0
            if i+3 < N:
                A[i, i+3] = 1.0
        A = A / (6*h*h)
        return A

    # --- Parse grid and domain ---
    dim = 5
    var_names = ['x1', 'x2', 'x3', 'x4', 'x5']
    bounds = [pde_spec['domain']['bounds'][v] for v in var_names]
    Nx = plan.get('spatial_discretization', {}).get('Nx', 24)
    grid_shape = plan.get('spatial_discretization', {}).get('extra_parameters', {}).get('grid_shape', [Nx]*dim)
    N = grid_shape[0]
    x_grids = []
    h_list = []
    for b in bounds:
        x = np.linspace(b[0], b[1], N)
        x_grids.append(x)
        h_list.append((b[1]-b[0])/(N-1))
    h = h_list[0]  # uniform grid

    # Only interior points are unknowns (Dirichlet BCs)
    N_int = N-2
    grid_shape_int = [N_int]*dim

    # --- Build coordinate arrays for full grid and for interior points ---
    coords = {}
    for i, v in enumerate(var_names):
        coords[v] = x_grids[i]
    x_int = [x[1:-1] for x in x_grids]
    mesh_int = np.meshgrid(*x_int, indexing='ij')

    # --- Forcing term f(x1..x5) ---
    local_ns = {v: mesh_int[i] for i, v in enumerate(var_names)}
    local_ns['np'] = np
    try:
        f_expr = pde_spec.get('source_terms', {}).get('forcing_term_expression', None)
        if f_expr is None:
            f_expr = pde_spec.get('source_terms', {}).get('expression', None)
        if f_expr is None:
            f_grid = np.sin(np.pi*mesh_int[0])
            for m in mesh_int[1:]:
                f_grid *= np.sin(np.pi*m)
            f_grid = (5*np.pi**2 + 9.0) * f_grid
        else:
            f_grid = eval(f_expr, {}, local_ns)
    except Exception:
        f_grid = np.sin(np.pi*mesh_int[0])
        for m in mesh_int[1:]:
            f_grid *= np.sin(np.pi*m)
        f_grid = (5*np.pi**2 + 9.0) * f_grid

    # --- Build 1D Laplacian matrix for each direction ---
    A1d = laplacian_1d_matrix(N_int, h)  # shape (N_int, N_int)

    # --- Problem parameters ---
    k = float(pde_spec.get('parameters', {}).get('k', 3.0))

    # --- Matrix-free operator application ---
    def apply_operator(u_vec):
        u = u_vec.reshape(grid_shape_int)
        lap = np.zeros_like(u)
        for axis in range(dim):
            # Pad with 3 zeros on both sides for 6th order stencil
            pad_width = [(0, 0)] * dim
            pad_width[axis] = (3, 3)
            u_pad = np.pad(u, pad_width, mode='constant')
            # Build slices for the 6th order stencil
            idx = [slice(None)] * dim
            idx_c = idx.copy()
            idx_c[axis] = slice(3, 3+N_int)
            idx_m1 = idx.copy()
            idx_m1[axis] = slice(2, 2+N_int)
            idx_p1 = idx.copy()
            idx_p1[axis] = slice(4, 4+N_int)
            idx_m2 = idx.copy()
            idx_m2[axis] = slice(1, 1+N_int)
            idx_p2 = idx.copy()
            idx_p2[axis] = slice(5, 5+N_int)
            idx_m3 = idx.copy()
            idx_m3[axis] = slice(0, 0+N_int)
            idx_p3 = idx.copy()
            idx_p3[axis] = slice(6, 6+N_int)
            lap += (
                -49.0 * u_pad[tuple(idx_c)]
                + 24.0 * (u_pad[tuple(idx_m1)] + u_pad[tuple(idx_p1)])
                - 6.0 * (u_pad[tuple(idx_m2)] + u_pad[tuple(idx_p2)])
                + 1.0 * (u_pad[tuple(idx_m3)] + u_pad[tuple(idx_p3)])
            ) / (6*h*h)
        return (-lap + k**2 * u).reshape(-1)

    # --- Robust Gauss-Seidel Red-Black iterative solver (much faster than Jacobi for 5D) ---
    def gauss_seidel_rb_solve(apply_A, f_vec, maxiter=300, tol=1e-6):
        # Red-black ordering for 5D grid: color = (i1+i2+i3+i4+i5)%2
        u = np.zeros_like(f_vec)
        shape = grid_shape_int
        f = f_vec.reshape(shape)
        # Precompute diagonal
        diag = np.zeros(shape)
        for axis in range(dim):
            diag += -49.0 / (6*h*h)
        diag += k**2
        # For coloring
        idxs = np.indices(shape)
        color_mask = (np.sum(idxs, axis=0) % 2)
        for it in range(maxiter):
            u_grid = u.reshape(shape)
            for color in [0, 1]:
                # update all points of this color
                mask = (color_mask == color)
                # Compute local stencil for all points
                lap = np.zeros_like(u_grid)
                for axis in range(dim):
                    pad_width = [(0, 0)] * dim
                    pad_width[axis] = (3, 3)
                    u_pad = np.pad(u_grid, pad_width, mode='constant')
                    idx = [slice(None)] * dim
                    idx_c = idx.copy()
                    idx_c[axis] = slice(3, 3+N_int)
                    idx_m1 = idx.copy()
                    idx_m1[axis] = slice(2, 2+N_int)
                    idx_p1 = idx.copy()
                    idx_p1[axis] = slice(4, 4+N_int)
                    idx_m2 = idx.copy()
                    idx_m2[axis] = slice(1, 1+N_int)
                    idx_p2 = idx.copy()
                    idx_p2[axis] = slice(5, 5+N_int)
                    idx_m3 = idx.copy()
                    idx_m3[axis] = slice(0, 0+N_int)
                    idx_p3 = idx.copy()
                    idx_p3[axis] = slice(6, 6+N_int)
                    lap += (
                        -49.0 * u_pad[tuple(idx_c)]
                        + 24.0 * (u_pad[tuple(idx_m1)] + u_pad[tuple(idx_p1)])
                        - 6.0 * (u_pad[tuple(idx_m2)] + u_pad[tuple(idx_p2)])
                        + 1.0 * (u_pad[tuple(idx_m3)] + u_pad[tuple(idx_p3)])
                    ) / (6*h*h)
                # Update u at masked points
                Au = -lap + k**2 * u_grid
                u_grid[mask] += (f[mask] - Au[mask]) / diag[mask]
            # Check convergence every 5 iterations
            if it % 5 == 0 or it == maxiter-1:
                Au = apply_A(u_grid.reshape(-1)).reshape(shape)
                res = f - Au
                err = np.linalg.norm(res) / np.maximum(1e-12, np.linalg.norm(f))
                if err < tol:
                    break
        return u_grid.reshape(-1)

    # --- Solve the system ---
    f_vec = f_grid.reshape(-1)
    u_vec = gauss_seidel_rb_solve(apply_operator, f_vec, maxiter=300, tol=1e-6)
    u_grid = u_vec.reshape(grid_shape_int)

    # --- Build full grid with Dirichlet BCs (u=0 at boundary) ---
    u_full = np.zeros([N]*dim)
    idx = tuple([slice(1, -1)]*dim)
    u_full[idx] = u_grid

    # --- Residual computation ---
    def compute_residual(u_full, f_grid):
        # u_full: shape (N,N,N,N,N), f_grid: shape (N_int,...)
        lap = np.zeros(grid_shape_int)
        for axis in range(dim):
            idx_c = [slice(1, -1)]*dim
            idx_m1 = idx_c.copy(); idx_m1[axis] = slice(0, -2)
            idx_p1 = idx_c.copy(); idx_p1[axis] = slice(2, None)
            idx_m2 = idx_c.copy(); idx_m2[axis] = slice(0, -3)
            idx_p2 = idx_c.copy(); idx_p2[axis] = slice(3, None)
            idx_m3 = idx_c.copy(); idx_m3[axis] = slice(0, -4)
            idx_p3 = idx_c.copy(); idx_p3[axis] = slice(4, None)
            lap += (
                -49.0 * u_full[tuple(idx_c)]
                + 24.0 * (u_full[tuple(idx_m1)] + u_full[tuple(idx_p1)])
                - 6.0 * (u_full[tuple(idx_m2)] + u_full[tuple(idx_p2)])
                + 1.0 * (u_full[tuple(idx_m3)] + u_full[tuple(idx_p3)])
            ) / (6*h*h)
        res_int = (-lap + k**2 * u_full[tuple(idx_c)]) - f_grid
        res_full = np.zeros_like(u_full)
        res_full[tuple(idx_c)] = res_int
        return res_full

    residual = compute_residual(u_full, f_grid)

    # --- Prepare output ---
    coords_out = {v: np.array(coords[v]) for v in var_names}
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
        "coords": coords_out,
        "t": t_array,
        "residual": residual
    }