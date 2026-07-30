import numpy as np

def solve_pde(pde_spec, plan):
    # Domain and grid
    Lx = pde_spec['domain']['x_max'] - pde_spec['domain']['x_min']
    Ly = pde_spec['domain']['y_max'] - pde_spec['domain']['y_min']
    Lz = pde_spec['domain']['z_max'] - pde_spec['domain']['z_min']
    x0, x1 = pde_spec['domain']['x_min'], pde_spec['domain']['x_max']
    y0, y1 = pde_spec['domain']['y_min'], pde_spec['domain']['y_max']
    z0, z1 = pde_spec['domain']['z_min'], pde_spec['domain']['z_max']
    t0, t1 = pde_spec['t_span']
    c = pde_spec['parameters']['c']

    # Grid size (choose moderate for demonstration)
    Nx = 32
    Ny = 32
    Nz = 32
    dx = (x1 - x0) / Nx
    dy = (y1 - y0) / Ny
    dz = (z1 - z0) / Nz

    x = np.linspace(x0, x1, Nx, endpoint=False)
    y = np.linspace(y0, y1, Ny, endpoint=False)
    z = np.linspace(z0, z1, Nz, endpoint=False)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')

    # Time step (CFL for 3D Maxwell: dt <= dx/(c*sqrt(3)))
    dt = 0.4 * min(dx, dy, dz) / (c * np.sqrt(3))
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust so t1 is hit exactly
    t = np.linspace(t0, t1, Nt+1)

    # Initial condition
    E = np.zeros((3, Nx, Ny, Nz))
    B = np.zeros((3, Nx, Ny, Nz))
    # E = (0, sin(x), 0), B = (0, 0, sin(x))
    E[0] = 0
    E[1] = np.sin(X)
    E[2] = 0
    B[0] = 0
    B[1] = 0
    B[2] = np.sin(X)

    # Helper: periodic finite difference (central, 2nd order)
    def curl(F):
        # F: (3, Nx, Ny, Nz)
        Fx, Fy, Fz = F[0], F[1], F[2]
        dFy_dz = (np.roll(Fy, -1, axis=2) - np.roll(Fy, 1, axis=2)) / (2*dz)
        dFz_dy = (np.roll(Fz, -1, axis=1) - np.roll(Fz, 1, axis=1)) / (2*dy)
        dFz_dx = (np.roll(Fz, -1, axis=0) - np.roll(Fz, 1, axis=0)) / (2*dx)
        dFx_dz = (np.roll(Fx, -1, axis=2) - np.roll(Fx, 1, axis=2)) / (2*dz)
        dFx_dy = (np.roll(Fx, -1, axis=1) - np.roll(Fx, 1, axis=1)) / (2*dy)
        dFy_dx = (np.roll(Fy, -1, axis=0) - np.roll(Fy, 1, axis=0)) / (2*dx)
        curl_x = dFz_dy - dFy_dz
        curl_y = dFx_dz - dFz_dx
        curl_z = dFy_dx - dFx_dy
        return np.stack([curl_x, curl_y, curl_z], axis=0)

    # Storage for solution at all times (optional: only final time for memory)
    # For output, store only final time
    E_out = np.copy(E)
    B_out = np.copy(B)

    # Time stepping: Leapfrog (Yee) scheme
    # Stagger B by half a timestep
    B_half = B + 0.5 * dt * (-curl(E))
    for n in range(Nt):
        # E^{n+1} = E^n + dt * curl(B^{n+1/2})
        E_new = E + dt * curl(B_half)
        # B^{n+3/2} = B^{n+1/2} - dt * curl(E^{n+1})
        B_half_new = B_half - dt * curl(E_new)
        E = E_new
        B_half = B_half_new
    # Recover B at final time (centered at t1)
    B = B_half + 0.5 * dt * (-curl(E))

    # Residual: pointwise |E_t - curl B| + |B_t + curl E| at final time
    # Approximate time derivatives by backward difference
    # Step back one dt to get E_prev, B_prev
    # (Re-run last step with dt negative)
    E_prev = E - dt * curl(B_half)
    B_half_prev = B_half + dt * curl(E)
    B_prev = B_half_prev + 0.5 * dt * (-curl(E_prev))

    E_t = (E - E_prev) / dt
    B_t = (B - B_prev) / dt
    res_E = np.abs(E_t - curl(B))
    res_B = np.abs(B_t + curl(E))
    residual = np.sum(res_E, axis=0) + np.sum(res_B, axis=0)  # shape (Nx,Ny,Nz)

    # Output
    coords = {'x': x, 'y': y, 'z': z, 't': t[-1]}
    u = {'E': E, 'B': B}
    return {'u': u, 'coords': coords, 'residual': residual}
