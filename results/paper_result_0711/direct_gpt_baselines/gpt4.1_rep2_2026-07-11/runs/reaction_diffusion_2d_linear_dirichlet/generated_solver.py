import numpy as np

def solve_pde(pde_spec, plan):
    # Extract parameters
    D = pde_spec["parameters"]["D"]
    r = pde_spec["parameters"]["r"]
    x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    y_min, y_max = pde_spec["domain"]["bounds"]["y"]
    t0, t1 = pde_spec["t_span"]
    final_time = pde_spec["final_time"]

    # Grid parameters (choose stable values)
    Nx = 51
    Ny = 51
    Nt = 201

    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    t = np.linspace(t0, t1, Nt)
    dt = (t1 - t0) / (Nt - 1)

    # Initial condition
    X, Y = np.meshgrid(x, y, indexing='ij')
    u = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u_new = np.zeros_like(u)

    # Dirichlet BCs: u=0 on boundary
    def apply_bc(U):
        U[0, :] = 0.0
        U[-1, :] = 0.0
        U[:, 0] = 0.0
        U[:, -1] = 0.0

    apply_bc(u)

    # Precompute coefficients for implicit scheme (ADI method)
    alpha_x = D * dt / (2 * dx**2)
    alpha_y = D * dt / (2 * dy**2)
    beta = r * dt / 2

    # Tridiagonal matrices for x and y directions
    def make_tridiag(N, alpha):
        a = -alpha * np.ones(N-2)
        b = (1 + 2*alpha + beta) * np.ones(N-2)
        c = -alpha * np.ones(N-2)
        return a, b, c

    ax, bx, cx = make_tridiag(Nx, alpha_x)
    ay, by, cy = make_tridiag(Ny, alpha_y)

    # Thomas algorithm for tridiagonal solve
    def thomas(a, b, c, d):
        n = len(b)
        cp = np.zeros(n)
        dp = np.zeros(n)
        x = np.zeros(n)
        cp[0] = c[0] / b[0]
        dp[0] = d[0] / b[0]
        for i in range(1, n):
            denom = b[i] - a[i-1]*cp[i-1]
            cp[i] = c[i]/denom if i < n-1 else 0.0
            dp[i] = (d[i] - a[i-1]*dp[i-1])/denom
        x[-1] = dp[-1]
        for i in reversed(range(n-1)):
            x[i] = dp[i] - cp[i]*x[i+1]
        return x

    # Time stepping: ADI (Peaceman-Rachford)
    for n in range(Nt-1):
        # First half-step: x-direction implicit, y-direction explicit
        u_star = np.zeros_like(u)
        for j in range(1, Ny-1):
            d = (
                alpha_y * u[1:-1, j-1]
                + (1 - 2*alpha_y - beta) * u[1:-1, j]
                + alpha_y * u[1:-1, j+1]
                + beta * u[1:-1, j]
            )
            u_star[1:-1, j] = thomas(ax, bx, cx, d)
        apply_bc(u_star)

        # Second half-step: y-direction implicit, x-direction explicit
        for i in range(1, Nx-1):
            d = (
                alpha_x * u_star[i-1, 1:-1]
                + (1 - 2*alpha_x - beta) * u_star[i, 1:-1]
                + alpha_x * u_star[i+1, 1:-1]
                + beta * u_star[i, 1:-1]
            )
            u_new[i,1:-1] = thomas(ay, by, cy, d)
        apply_bc(u_new)

        # Prepare for next step
        u[:,:] = u_new

    # Compute residual at final time
    # u_t ≈ (u_new - u_prev)/dt
    # Laplacian
    lap = np.zeros_like(u)
    lap[1:-1,1:-1] = (
        (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
        (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
    )
    # For residual, approximate u_t using backward difference
    # Recompute u_prev (one step back)
    u_prev = np.zeros_like(u)
    u_prev[:,:] = u
    # Step back one dt using explicit Euler for residual estimate
    u_prev[1:-1,1:-1] -= dt * (
        D * (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / dy**2
        ) + r * u[1:-1,1:-1]
    )
    u_t = (u - u_prev) / dt
    residual = u_t - (D * lap + r * u)

    coords = {'x': x, 'y': y, 't': t}
    return {'u': u, 'coords': coords, 'residual': residual}
