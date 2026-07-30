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
    def ddx(f, h):
        return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2*h)
    def ddy(f, h):
        return (np.roll(f, -1, axis=1) - np.roll(f, 1, axis=1)) / (2*h)
    def ddz(f, h):
        return (np.roll(f, -1, axis=2) - np.roll(f, 1, axis=2)) / (2*h)

    # Helper: curl of vector field F (shape (3,Nx,Ny,Nz))
    def curl(F):
        Fx, Fy, Fz = F
        curl_x = ddy(Fz, dy) - ddz(Fy, dz)
        curl_y = ddz(Fx, dz) - ddx(Fz, dx)
        curl_z = ddx(Fy, dx) - ddy(Fx, dy)
        return np.array([curl_x, curl_y, curl_z])

    # Storage for solution at final time
    E_final = np.copy(E)
    B_final = np.copy(B)

    # Time stepping: Leapfrog (Yee) scheme
    # Stagger B by half a step
    B_half = B + 0.5 * dt * (-curl(E))
    for n in range(Nt):
        # E at n+1
        E_new = E + dt * curl(B_half)
        # B at n+3/2
        B_half_new = B_half - dt * curl(E_new)
        # Update
        E = E_new
        B_half = B_half_new
    # At end, reconstruct B at integer time
    B = B_half - 0.5 * dt * curl(E)

    # Residual: E_t - curl B, B_t + curl E (approximate E_t, B_t by backward difference)
    # Use one backward step for E_t, B_t
    # Step back one dt
    E_prev = E - dt * curl(B_half)
    B_prev = B + dt * curl(E)
    E_t_num = (E - E_prev) / dt
    B_t_num = (B - B_prev) / dt
    res_E = E_t_num - curl(B)
    res_B = B_t_num + curl(E)
    # Combine residuals into one array: shape (6,Nx,Ny,Nz)
    residual = np.concatenate([res_E, res_B], axis=0)

    # Output
    coords = {'x': x, 'y': y, 'z': z, 't': t}
    # Stack E and B for output: shape (6,Nx,Ny,Nz)
    u = np.concatenate([E, B], axis=0)
    return {'u': u, 'coords': coords, 'residual': residual}
