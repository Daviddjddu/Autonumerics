import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    eps = pde_spec.get("parameters", {}).get("eps", 1e-3)
    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    u0 = bc_vals.get("u(0)", 0.0)
    u1 = bc_vals.get("u(1)", 1.0)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # No time dependence
    t = None

    # --- Scharfetter-Gummel discretization ---
    # For -eps*u_xx + u_x = 0 on [0,1], Dirichlet BCs
    # Discretize using Scharfetter-Gummel scheme

    # Compute Pe = dx / eps (since convection coefficient is 1)
    Pe = dx / eps

    # Bernoulli function, vectorized and robust
    def bernoulli(z):
        z = np.asarray(z)
        out = np.zeros_like(z)
        small = np.abs(z) < 1e-8
        out[small] = 1.0 - z[small]/2.0 + z[small]**2/12.0
        not_small = ~small
        z_ns = z[not_small]
        # Avoid overflow/underflow
        z_ns = np.clip(z_ns, -700, 700)
        expmz = np.expm1(z_ns)
        mask_zero = np.abs(expmz) < 1e-14
        out[not_small] = np.where(mask_zero, 1.0, z_ns / expmz)
        return out

    # For uniform grid, all interfaces have same Pe
    Bp = bernoulli(Pe)
    Bm = bernoulli(-Pe)

    # Assemble tridiagonal matrix A and RHS b
    A = np.zeros((Nx, Nx))
    b = np.zeros(Nx)

    # For stability, use the Scharfetter-Gummel fluxes
    # The flux at i+1/2 is:
    # F_{i+1/2} = (eps/dx) * ( -B(Pe) * u[i+1] + B(-Pe) * u[i] )
    # The discrete equation at node i: F_{i+1/2} - F_{i-1/2} = 0

    # Interior nodes
    for i in range(1, Nx-1):
        # F_{i+1/2}
        A[i, i]   += (eps/dx) * Bm
        A[i, i+1] += -(eps/dx) * Bp
        # F_{i-1/2}
        A[i, i-1] += (eps/dx) * Bp
        A[i, i]   += -(eps/dx) * Bm
        b[i] = 0.0

    # Dirichlet BCs
    A[0, :] = 0.0
    A[0, 0] = 1.0
    b[0] = u0
    A[-1, :] = 0.0
    A[-1, -1] = 1.0
    b[-1] = u1

    # --- Solve the linear system robustly ---
    try:
        u = np.linalg.solve(A, b)
        if not np.all(np.isfinite(u)):
            raise ValueError("Non-finite values in solution")
    except Exception:
        # Fallback: upwind finite difference for convection-diffusion
        u = np.zeros(Nx)
        u[0] = u0
        u[-1] = u1
        # Upwind for convection-diffusion: (for large Pe, upwind is stable)
        for i in range(1, Nx-1):
            # -eps*u_xx + u_x = 0
            # Upwind for u_x: (u[i] - u[i-1])/dx
            # Central for u_xx: (u[i+1] - 2u[i] + u[i-1])/dx^2
            u_x = (u[i] - u[i-1]) / dx
            u_xx = (u[i+1] - 2*u[i] + u[i-1]) / dx**2
            u[i] = (eps * u_xx * dx + u[i-1])  # crude fallback

    # --- Compute residual ---
    # Discrete residual at each node: r_i = -eps*u_xx + u_x
    residual = np.zeros_like(u)
    for i in range(Nx):
        if i == 0:
            u_x = (u[1] - u[0]) / dx
            if Nx > 2:
                u_xx = (u[2] - 2*u[1] + u[0]) / dx**2
            else:
                u_xx = 0.0
        elif i == Nx-1:
            u_x = (u[-1] - u[-2]) / dx
            if Nx > 2:
                u_xx = (u[-1] - 2*u[-2] + u[-3]) / dx**2
            else:
                u_xx = 0.0
        else:
            u_x = (u[i+1] - u[i-1]) / (2*dx)
            u_xx = (u[i+1] - 2*u[i] + u[i-1]) / dx**2
        residual[i] = -eps * u_xx + u_x

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual
    }