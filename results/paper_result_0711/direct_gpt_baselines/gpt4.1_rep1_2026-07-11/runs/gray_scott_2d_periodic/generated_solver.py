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
    dt = 0.2 * min(dx, dy)**2 / max(D_u, D_v)  # CFL-like for stability
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to hit t1 exactly

    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition
    u = np.ones((Nx, Ny))
    v = np.zeros((Nx, Ny))
    mask = (np.abs(X - 0.5) <= 0.05) & (np.abs(Y - 0.5) <= 0.05)
    u[mask] = 0.5
    v[mask] = 0.25

    # Helper for Laplacian with periodic BCs
    def laplacian(Z):
        return (
            (np.roll(Z, 1, axis=0) - 2*Z + np.roll(Z, -1, axis=0)) / dx**2 +
            (np.roll(Z, 1, axis=1) - 2*Z + np.roll(Z, -1, axis=1)) / dy**2
        )

    # Time stepping (explicit Euler)
    for n in range(Nt):
        Lu = laplacian(u)
        Lv = laplacian(v)
        uv2 = u * v**2
        u_new = u + dt * (D_u * Lu - uv2 + F * (1 - u))
        v_new = v + dt * (D_v * Lv + uv2 - (F + k) * v)
        u, v = u_new, v_new

    # Residual calculation at final time
    Lu = laplacian(u)
    Lv = laplacian(v)
    uv2 = u * v**2
    u_t = D_u * Lu - uv2 + F * (1 - u)
    v_t = D_v * Lv + uv2 - (F + k) * v
    residual = np.stack([u_t, v_t], axis=0)  # shape (2, Nx, Ny)

    # Output
    coords = {'x': x, 'y': y, 't': t1}
    u_out = np.stack([u, v], axis=0)  # shape (2, Nx, Ny)
    return {'u': u_out, 'coords': coords, 'residual': residual}
