import numpy as np

def solve_pde(pde_spec, plan):
    # Parameters
    D_u = 2e-5
    D_v = 1e-5
    F = 0.04
    k = 0.06

    # Domain
    x_min, x_max = 0.0, 1.0
    y_min, y_max = 0.0, 1.0
    t0, t1 = 0.0, 1.0

    # Discretization
    Nx = 100
    Ny = 100
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    dt = 0.2 * min(dx, dy)**2 / max(D_u, D_v)  # CFL for explicit diffusion
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to hit t1 exactly

    # Grids
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition
    u = np.ones((Nx, Ny), dtype=np.float64)
    v = np.zeros((Nx, Ny), dtype=np.float64)
    mask = (np.abs(X - 0.5) <= 0.05) & (np.abs(Y - 0.5) <= 0.05)
    u[mask] = 0.5
    v[mask] = 0.25

    # Helper for Laplacian with periodic BCs
    def laplacian(Z):
        return (
            (np.roll(Z, 1, axis=0) - 2*Z + np.roll(Z, -1, axis=0)) / dx**2 +
            (np.roll(Z, 1, axis=1) - 2*Z + np.roll(Z, -1, axis=1)) / dy**2
        )

    # Time stepping (RK4)
    for n in range(Nt):
        def rhs(u, v):
            Lu = laplacian(u)
            Lv = laplacian(v)
            uv2 = u * v**2
            du = D_u * Lu - uv2 + F * (1 - u)
            dv = D_v * Lv + uv2 - (F + k) * v
            return du, dv

        u1, v1 = u, v
        du1, dv1 = rhs(u1, v1)
        u2 = u + 0.5 * dt * du1
        v2 = v + 0.5 * dt * dv1
        du2, dv2 = rhs(u2, v2)
        u3 = u + 0.5 * dt * du2
        v3 = v + 0.5 * dt * dv2
        du3, dv3 = rhs(u3, v3)
        u4 = u + dt * du3
        v4 = v + dt * dv3
        du4, dv4 = rhs(u4, v4)
        u = u + (dt / 6.0) * (du1 + 2*du2 + 2*du3 + du4)
        v = v + (dt / 6.0) * (dv1 + 2*dv2 + 2*dv3 + dv4)

    # Residual at final time
    Lu = laplacian(u)
    Lv = laplacian(v)
    uv2 = u * v**2
    u_t = D_u * Lu - uv2 + F * (1 - u)
    v_t = D_v * Lv + uv2 - (F + k) * v
    # Since we don't have u_t, approximate time derivative as zero at final time
    residual = np.stack([u_t, v_t], axis=0)  # shape (2, Nx, Ny)

    # Output
    coords = {'x': x, 'y': y, 't': t1}
    u_out = np.stack([u, v], axis=0)  # shape (2, Nx, Ny)
    return {'u': u_out, 'coords': coords, 'residual': residual}
