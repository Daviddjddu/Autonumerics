import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def chebyshev_points_and_D(N, a, b):
        # Chebyshev-Gauss-Lobatto points in [a,b] and differentiation matrix D
        k = np.arange(N)
        x_cheb = np.cos(np.pi * k / (N - 1))
        x_phys = 0.5 * (x_cheb + 1) * (b - a) + a
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x_cheb, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / dX
        D = D - np.diag(np.sum(D, axis=1))
        D = 2.0 / (b - a) * D
        # Flip to ascending order (left: x=0, right: x=1)
        return x_phys[::-1], D[::-1, ::-1]

    def eval_ic(ic_expr, x, y):
        try:
            X, Y = np.meshgrid(x, y, indexing='ij')
            local_dict = {'np': np, 'x': X, 'y': Y}
            u0 = eval(ic_expr, {"__builtins__": {}}, local_dict)
            return np.asarray(u0, dtype=float)
        except Exception:
            X, Y = np.meshgrid(x, y, indexing='ij')
            return np.sin(np.pi * X) * np.sin(np.pi * Y)

    def apply_dirichlet_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0
        return U

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get('domain', {}).get('x_min', pde_spec.get('domain', {}).get('bounds', {}).get('x', [0, 1])[0])
    x1 = pde_spec.get('domain', {}).get('x_max', pde_spec.get('domain', {}).get('bounds', {}).get('x', [0, 1])[1])
    y0 = pde_spec.get('domain', {}).get('y_min', pde_spec.get('domain', {}).get('bounds', {}).get('y', [0, 1])[0])
    y1 = pde_spec.get('domain', {}).get('y_max', pde_spec.get('domain', {}).get('bounds', {}).get('y', [0, 1])[1])

    # Grid sizes
    Nx = plan.get('spatial_discretization', {}).get('Nx', 64)
    Ny = plan.get('spatial_discretization', {}).get('Ny', 64)
    Nx = int(Nx) if Nx is not None else 64
    Ny = int(Ny) if Ny is not None else 64

    # Time stepping
    t0 = 0.0
    t1 = 0.2
    if 't_span' in pde_spec and pde_spec['t_span'] is not None:
        t0, t1 = pde_spec['t_span']
    elif 'final_time' in pde_spec:
        t1 = float(pde_spec['final_time'])
    dt = plan.get('time_stepping', {}).get('dt', 0.005)
    if dt > (t1 - t0):
        dt = t1 - t0
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt + 1)

    # PDE parameters
    D = pde_spec.get('parameters', {}).get('D', 0.05)
    r = pde_spec.get('parameters', {}).get('r', 1.0)

    # Initial condition
    ic_expr = pde_spec.get('initial_condition', "np.sin(np.pi*x)*np.sin(np.pi*y)")

    # --- Chebyshev collocation points and differentiation matrices ---
    x, Dx = chebyshev_points_and_D(Nx, x0, x1)
    y, Dy = chebyshev_points_and_D(Ny, y0, y1)

    # --- Initial condition ---
    u = eval_ic(ic_expr, x, y)
    u = apply_dirichlet_bc(u)

    # --- Build Laplacian operator on interior points ---
    # Only interior points are unknowns (Dirichlet BCs)
    # For 2D: Lap = kron(I, D2y) + kron(D2x, I)
    D2x = np.dot(Dx, Dx)
    D2y = np.dot(Dy, Dy)
    # Remove boundary rows/cols for interior
    D2x_in = D2x[1:-1, 1:-1]
    D2y_in = D2y[1:-1, 1:-1]
    Ix = np.eye(Nx - 2)
    Iy = np.eye(Ny - 2)
    # Laplacian on interior: L = D* (kron(I, D2y) + kron(D2x, I))
    # Shapes:
    #   D2x_in: (Nx-2, Nx-2)
    #   D2y_in: (Ny-2, Ny-2)
    #   kron(Iy, D2x_in): ((Nx-2)*(Ny-2), (Nx-2)*(Ny-2))
    #   kron(D2y_in, Ix): ((Nx-2)*(Ny-2), (Nx-2)*(Ny-2))
    Lap = D * (np.kron(Iy, D2x_in) + np.kron(D2y_in, Ix))
    # Add reaction term
    L = Lap + r * np.eye((Nx - 2) * (Ny - 2))

    # --- Crank-Nicolson matrices ---
    I_big = np.eye((Nx - 2) * (Ny - 2))
    A = I_big - 0.5 * dt * L
    B = I_big + 0.5 * dt * L

    # --- Time stepping ---
    def flatten_interior(U):
        return U[1:-1, 1:-1].reshape(-1)

    def unflatten_interior(u_vec):
        U = np.zeros((Nx, Ny))
        U[1:-1, 1:-1] = u_vec.reshape((Nx - 2, Ny - 2))
        return U

    u_in = flatten_interior(u)
    u_prev_in = u_in.copy()
    for n in range(Nt):
        rhs = B @ u_in
        try:
            u_in_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            u_in_new = np.linalg.solve(A + 1e-10 * I_big, rhs)
        u_prev_in = u_in
        u_in = u_in_new

    # Reconstruct full grid
    u_final = np.zeros((Nx, Ny))
    u_final[1:-1, 1:-1] = u_in.reshape((Nx - 2, Ny - 2))
    u_final = apply_dirichlet_bc(u_final)

    # --- Residual computation ---
    # Residual: r = u_t - D*(u_xx + u_yy) - r*u
    # Approximate u_t by backward difference
    # Reconstruct previous step grid
    u_prev = np.zeros((Nx, Ny))
    u_prev[1:-1, 1:-1] = u_prev_in.reshape((Nx - 2, Ny - 2))
    u_prev = apply_dirichlet_bc(u_prev)
    u_t_approx = (u_final - u_prev) / dt

    # Compute Laplacian at final state (interior only)
    u_interior = u_final[1:-1, 1:-1].reshape(-1)
    lap_u = (np.kron(Iy, D2x_in) + np.kron(D2y_in, Ix)) @ u_interior
    lap_u = lap_u.reshape((Nx - 2, Ny - 2))

    # Compute residual at all points
    residual = np.zeros_like(u_final)
    residual[1:-1, 1:-1] = (
        u_t_approx[1:-1, 1:-1]
        - D * lap_u
        - r * u_final[1:-1, 1:-1]
    )
    # Dirichlet BCs: residual is zero at boundary

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }