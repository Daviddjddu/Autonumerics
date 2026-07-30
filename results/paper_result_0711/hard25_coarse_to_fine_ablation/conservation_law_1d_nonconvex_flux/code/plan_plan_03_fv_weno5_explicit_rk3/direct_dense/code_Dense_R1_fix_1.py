import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def flux(u):
        # f(u) = u^2 * (1-u)^2
        return u**2 * (1 - u)**2

    def flux_prime(u):
        # f'(u) = 2u*(1-u)^2 - 2u^2*(1-u)
        return 2*u*(1-u)**2 - 2*u**2*(1-u)

    def initial_condition(x):
        # u(x,0) = 0.8 if x < 0 else 0.2
        return np.where(x < 0, 0.8, 0.2)

    def weno5_reconstruct(u, direction):
        """
        WENO5 reconstruction at cell interfaces.
        direction: +1 for right-going (flux at i+1/2), -1 for left-going (flux at i-1/2)
        Returns reconstructed values at interfaces (len = Nx+1)
        """
        Nx = len(u)
        eps = 1e-6
        fluxes = np.zeros(Nx+1)
        # For WENO5, need 2 ghost cells on each side for interface stencils
        # Here, u is already extended with ghost cells before being passed in
        # So, u should have length Nx+6 (3 ghost cells on each side)
        # We'll reconstruct at interfaces between cell centers

        # For interface i+1/2, stencil is u[i-2] to u[i+2] (i from 0 to Nx)
        # So valid i: i=0 to Nx (u[1] to u[Nx+2] are cell centers)
        # u[0] to u[Nx+5] (with 3 ghost cells on each side)
        # For interface i+1/2, the stencil is u[i:i+5] (i from 0 to Nx)
        # So for u_ext of length Nx+6, i in 0..Nx gives u[i:i+5] in-bounds

        if direction == +1:
            # Right-going (upwind left)
            for i in range(Nx+1):
                v = u[i:i+5]
                # Smoothness indicators (beta)
                beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
                beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
                beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
                gamma0 = 0.1
                gamma1 = 0.6
                gamma2 = 0.3
                alpha0 = gamma0 / (eps + beta0)**2
                alpha1 = gamma1 / (eps + beta1)**2
                alpha2 = gamma2 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                p0 = (1/3)*v[0] - (7/6)*v[1] + (11/6)*v[2]
                p1 = -(1/6)*v[1] + (5/6)*v[2] + (1/3)*v[3]
                p2 = (1/3)*v[2] + (5/6)*v[3] - (1/6)*v[4]
                fluxes[i] = w0*p0 + w1*p1 + w2*p2
        else:
            # Left-going (upwind right)
            for i in range(Nx+1):
                # For left-going, reverse stencil
                v = u[i+4:i-1:-1]
                beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
                beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
                beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
                gamma0 = 0.1
                gamma1 = 0.6
                gamma2 = 0.3
                alpha0 = gamma0 / (eps + beta0)**2
                alpha1 = gamma1 / (eps + beta1)**2
                alpha2 = gamma2 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                p0 = (1/3)*v[0] - (7/6)*v[1] + (11/6)*v[2]
                p1 = -(1/6)*v[1] + (5/6)*v[2] + (1/3)*v[3]
                p2 = (1/3)*v[2] + (5/6)*v[3] - (1/6)*v[4]
                fluxes[i] = w0*p0 + w1*p1 + w2*p2
        return fluxes

    def compute_numerical_flux(u):
        """
        Compute numerical flux at cell interfaces using WENO5 and Lax-Friedrichs flux splitting.
        Returns array of size Nx+1 (interfaces).
        """
        # u is the cell average array (length Nx)
        Nx = len(u)
        # Pad with 3 ghost cells on each side
        u_ext = np.pad(u, (3,3), mode='edge')
        # Lax-Friedrichs flux splitting
        a = np.max(np.abs(flux_prime(u_ext)))
        f_plus = 0.5 * (flux(u_ext) + a * u_ext)
        f_minus = 0.5 * (flux(u_ext) - a * u_ext)
        # Reconstruct f^+ from left, f^- from right
        fplus_iface = weno5_reconstruct(f_plus, direction=+1)
        fminus_iface = weno5_reconstruct(f_minus, direction=-1)
        # Numerical flux at interfaces
        return fplus_iface + fminus_iface

    def apply_outflow_bc(u):
        # Outflow: zero-gradient at boundaries (copy nearest interior value)
        u[0] = u[1]
        u[-1] = u[-2]
        return u

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get('domain', {}).get('x_min', -1.0)
    x_max = pde_spec.get('domain', {}).get('x_max', 1.0)
    Nx = plan.get('spatial_discretization', {}).get('Nx', 400)
    if Nx is None:
        Nx = 400
    # Grid
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # Time
    t0 = 0.0
    t_final = 0.4
    if 't_span' in pde_spec and pde_spec['t_span'] is not None:
        t0, t_final = float(pde_spec['t_span'][0]), float(pde_spec['t_span'][1])
    elif 'final_time' in pde_spec:
        t_final = float(pde_spec['final_time'])
    dt_plan = plan.get('time_stepping', {}).get('dt', None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Estimate dt by CFL
        max_speed = 1.0  # conservative
        dt = 0.4 * dx / max_speed
    # Recompute Nt so that t lands exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    # Output times
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    try:
        u0 = eval(pde_spec.get('initial_condition', '0.8 if x < 0 else 0.2'),
                  {"np": np, "x": x})
    except Exception:
        u0 = 0.8 * (x < 0) + 0.2 * (x >= 0)
    u = np.array(u0, dtype=float)

    # --- Time stepping: SSP RK3 ---
    for n in range(Nt):
        # Stage 1
        u0 = u.copy()
        # No need to pad here, compute_numerical_flux pads internally
        flux_iface = compute_numerical_flux(u)
        rhs = -(flux_iface[1:] - flux_iface[:-1]) / dx
        u1 = u + dt * rhs
        # Apply BC
        u1 = u1.copy()
        u1 = np.pad(u1, (1,1), mode='edge')
        u1 = apply_outflow_bc(u1)
        u1 = u1[1:-1]
        # Stage 2
        flux_iface = compute_numerical_flux(u1)
        rhs = -(flux_iface[1:] - flux_iface[:-1]) / dx
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs)
        # Apply BC
        u2 = u2.copy()
        u2 = np.pad(u2, (1,1), mode='edge')
        u2 = apply_outflow_bc(u2)
        u2 = u2[1:-1]
        # Stage 3
        flux_iface = compute_numerical_flux(u2)
        rhs = -(flux_iface[1:] - flux_iface[:-1]) / dx
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * rhs)
        # Apply BC
        u = u.copy()
        u = np.pad(u, (1,1), mode='edge')
        u = apply_outflow_bc(u)
        u = u[1:-1]

    # --- Residual computation ---
    # Compute residual at final state: r = (f(u)_{i+1/2} - f(u)_{i-1/2})/dx
    flux_iface = compute_numerical_flux(u)
    residual = (flux_iface[1:] - flux_iface[:-1]) / dx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }