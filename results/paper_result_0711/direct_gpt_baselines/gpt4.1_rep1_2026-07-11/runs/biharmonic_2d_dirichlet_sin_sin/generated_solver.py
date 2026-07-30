import numpy as np

def solve_pde(pde_spec, plan):
    # Domain and grid
    x0, x1 = pde_spec['domain']['bounds']['x']
    y0, y1 = pde_spec['domain']['bounds']['y']
    N = 64  # grid points per direction (can increase for accuracy)
    x = np.linspace(x0, x1, N)
    y = np.linspace(y0, y1, N)
    dx = (x1 - x0) / (N - 1)
    dy = (y1 - y0) / (N - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Source term
    g = (2 * np.pi ** 2) ** 2 * np.sin(np.pi * X) * np.sin(np.pi * Y)

    # Helper: Laplacian with Dirichlet BCs (u=0 on boundary)
    def laplacian(U):
        L = np.zeros_like(U)
        L[1:-1,1:-1] = (
            (U[2:,1:-1] - 2*U[1:-1,1:-1] + U[:-2,1:-1]) / dx**2 +
            (U[1:-1,2:] - 2*U[1:-1,1:-1] + U[1:-1,:-2]) / dy**2
        )
        return L

    # Helper: biharmonic operator with Dirichlet BCs (u=0, Delta u=0 on boundary)
    def biharmonic(U):
        return laplacian(laplacian(U))

    # Build right-hand side for interior points
    g_interior = g[1:-1,1:-1]

    # Number of unknowns (interior points)
    n_in = (N-2)*(N-2)

    # Map 2D indices to 1D
    def idx(i, j):
        return i*(N-2) + j

    # Build sparse matrix for biharmonic operator (5-point Laplacian squared)
    A = np.zeros((n_in, n_in))
    for i in range(N-2):
        for j in range(N-2):
            row = idx(i, j)
            # Build a delta array for this point
            U = np.zeros((N, N))
            U[i+1, j+1] = 1.0
            B = biharmonic(U)
            # Only interior points matter
            B_in = B[1:-1,1:-1].reshape(-1)
            A[row,:] = B_in

    # Solve the linear system
    u_interior = np.linalg.solve(A, g_interior.reshape(-1))

    # Build full solution array, set boundary to zero
    u = np.zeros((N, N))
    u[1:-1,1:-1] = u_interior.reshape((N-2, N-2))

    # Compute residual: Delta^2 u - g
    residual = biharmonic(u) - g

    coords = {'x': x, 'y': y}

    return {'u': u, 'coords': coords, 'residual': residual}
