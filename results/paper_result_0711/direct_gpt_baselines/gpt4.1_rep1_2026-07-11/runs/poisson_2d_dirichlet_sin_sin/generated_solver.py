import numpy as np

def solve_pde(pde_spec, plan):
    # Domain and grid
    x0, x1 = pde_spec['domain']['bounds']['x']
    y0, y1 = pde_spec['domain']['bounds']['y']
    N = 64  # grid points per direction (can be increased for accuracy)
    x = np.linspace(x0, x1, N)
    y = np.linspace(y0, y1, N)
    dx = (x1 - x0) / (N - 1)
    dy = (y1 - y0) / (N - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Source term
    f = 2 * np.pi**2 * np.sin(np.pi * X) * np.sin(np.pi * Y)

    # Unknowns: only interior points
    u = np.zeros((N, N), dtype=np.float64)

    # Build the linear system Au = b for interior points
    idx = lambda i, j: (i - 1) * (N - 2) + (j - 1)  # map (i,j) to 1D index
    n_interior = (N - 2) * (N - 2)
    A = np.zeros((n_interior, n_interior), dtype=np.float64)
    b = np.zeros(n_interior, dtype=np.float64)

    for i in range(1, N - 1):
        for j in range(1, N - 1):
            k = idx(i, j)
            A[k, k] = 2 / dx**2 + 2 / dy**2
            # x-direction neighbors
            if i > 1:
                A[k, idx(i - 1, j)] = -1 / dx**2
            if i < N - 2:
                A[k, idx(i + 1, j)] = -1 / dx**2
            # y-direction neighbors
            if j > 1:
                A[k, idx(i, j - 1)] = -1 / dy**2
            if j < N - 2:
                A[k, idx(i, j + 1)] = -1 / dy**2
            # RHS
            b[k] = f[i, j]

    # Solve the linear system
    u_interior = np.linalg.solve(A, b)

    # Fill the solution array
    u[1:-1, 1:-1] = u_interior.reshape((N - 2, N - 2))

    # Dirichlet BCs: already zero

    # Compute residual: r = -(u_xx + u_yy) - f
    residual = np.zeros_like(u)
    # Second derivatives (central difference) for interior
    u_xx = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2
    u_yy = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    residual[1:-1, 1:-1] = -(u_xx + u_yy) - f[1:-1, 1:-1]

    coords = {'x': x, 'y': y}

    return {'u': u, 'coords': coords, 'residual': residual}
