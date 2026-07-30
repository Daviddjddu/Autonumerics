import numpy as np

def solve_pde(pde_spec, plan):
    # Parameters
    D = float(pde_spec['parameters']['D'])
    lam = float(pde_spec['parameters']['lambda'])
    L = float(pde_spec['parameters']['L'])
    t0, t1 = pde_spec['t_span']
    Nx = Ny = 81  # grid points in x and y
    Nt = 201      # time steps
    x = np.linspace(-L, L, Nx)
    y = np.linspace(-L, L, Ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]
    t = np.linspace(t0, t1, Nt)
    dt = t[1] - t[0]
    X, Y = np.meshgrid(x, y, indexing='ij')

    # Initial condition
    rho0 = (1/(2*np.pi))*np.exp(-(X**2 + Y**2)/2)
    rho = rho0.copy()
    rho_new = np.zeros_like(rho)

    # Precompute coefficients for ADI
    rx = D * dt / (2*dx*dx)
    ry = D * dt / (2*dy*dy)
    ax = lam * dt / (4*dx)
    ay = lam * dt / (4*dy)

    # Dirichlet BC: zero at boundary (since no explicit value, assume zero)
    def apply_bc(u):
        u[0, :] = 0
        u[-1, :] = 0
        u[:, 0] = 0
        u[:, -1] = 0

    # Thomas algorithm for tridiagonal systems
    def thomas(a, b, c, d):
        n = len(d)
        c_ = np.zeros(n-1)
        d_ = np.zeros(n)
        c_[0] = c[0]/b[0]
        d_[0] = d[0]/b[0]
        for i in range(1, n-1):
            denom = b[i] - a[i-1]*c_[i-1]
            c_[i] = c[i]/denom
            d_[i] = (d[i] - a[i-1]*d_[i-1])/denom
        d_[-1] = (d[-1] - a[-2]*d_[-2])/(b[-1] - a[-2]*c_[-2])
        x = np.zeros(n)
        x[-1] = d_[-1]
        for i in reversed(range(n-1)):
            x[i] = d_[i] - c_[i]*x[i+1]
        return x

    # ADI method
    for n in range(1, Nt):
        # Step 1: x-direction implicit, y-direction explicit
        rho_half = np.zeros_like(rho)
        for j in range(1, Ny-1):
            # Tridiagonal coefficients for x
            a = -rx + ax * x[1:-1]
            b = 1 + 2*rx
            c = -rx - ax * x[1:-1]
            d = (
                (1 - 2*rx)*rho[1:-1, j]
                + (rx + ax * x[2:]) * rho[2:, j]
                + (rx - ax * x[:-2]) * rho[:-2, j]
                + dt/2 * (
                    ry * (rho[1:-1, j+1] - 2*rho[1:-1, j] + rho[1:-1, j-1])
                    + ay * ( (y[j+1]*rho[1:-1, j+1] - y[j-1]*rho[1:-1, j-1])/(2*dy) )
                )
            )
            # Dirichlet BC
            d[0]  -= a[0]*0
            d[-1] -= c[-1]*0
            rho_half[1:-1, j] = thomas(a, b*np.ones(Nx-2), c, d)
        apply_bc(rho_half)

        # Step 2: y-direction implicit, x-direction explicit
        for i in range(1, Nx-1):
            # Tridiagonal coefficients for y
            a = -ry + ay * y[1:-1]
            b = 1 + 2*ry
            c = -ry - ay * y[1:-1]
            d = (
                (1 - 2*ry)*rho_half[i,1:-1]
                + (ry + ay * y[2:]) * rho_half[i,2:]
                + (ry - ay * y[:-2]) * rho_half[i,:-2]
                + dt/2 * (
                    rx * (rho_half[i+1,1:-1] - 2*rho_half[i,1:-1] + rho_half[i-1,1:-1])
                    + ax * ( (x[i+1]*rho_half[i+1,1:-1] - x[i-1]*rho_half[i-1,1:-1])/(2*dx) )
                )
            )
            # Dirichlet BC
            d[0]  -= a[0]*0
            d[-1] -= c[-1]*0
            rho_new[i,1:-1] = thomas(a, b*np.ones(Ny-2), c, d)
        apply_bc(rho_new)
        rho[:,:] = rho_new

    # Residual computation at final time
    # Compute all terms at t1
    dudt = (rho - rho0) / (Nt*dt)  # crude estimate, but for residual at t1, use backward difference
    # Second derivatives
    d2udx2 = np.zeros_like(rho)
    d2udy2 = np.zeros_like(rho)
    d2udx2[1:-1,:] = (rho[2:,:] - 2*rho[1:-1,:] + rho[:-2,:]) / dx**2
    d2udy2[:,1:-1] = (rho[:,2:] - 2*rho[:,1:-1] + rho[:,:-2]) / dy**2
    # First derivatives
    dudx = np.zeros_like(rho)
    dudy = np.zeros_like(rho)
    dudx[1:-1,:] = (rho[2:,:] - rho[:-2,:]) / (2*dx)
    dudy[:,1:-1] = (rho[:,2:] - rho[:,:-2]) / (2*dy)
    # Drift terms
    drift_x = lam * (x[:,None] * rho)
    drift_y = lam * (y[None,:] * rho)
    d_driftx_dx = np.zeros_like(rho)
    d_drifty_dy = np.zeros_like(rho)
    d_driftx_dx[1:-1,:] = (drift_x[2:,:] - drift_x[:-2,:]) / (2*dx)
    d_drifty_dy[:,1:-1] = (drift_y[:,2:] - drift_y[:,:-2]) / (2*dy)
    # Residual
    residual = dudt - D*(d2udx2 + d2udy2) - (d_driftx_dx + d_drifty_dy)

    # Output
    coords = {'x': x, 'y': y, 't': t}
    return {'u': rho, 'coords': coords, 'residual': residual}
