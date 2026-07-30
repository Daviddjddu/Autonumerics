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
        # Pad u with 3 ghost cells on each side for stencil
        u_ext = np.pad(u, (3,3), mode='edge')
        fluxes = np.zeros(Nx+1)
        eps = 1e-6

        if direction == +1:
            # Right-going (upwind left)
            for i in range(Nx+1):
                # stencil: u_{i-2}, u_{i-1}, u_{i}, u_{i+1}, u_{i+2}
                v = u_ext[i:i+5]
                # Smoothness indicators (beta)
                beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
                beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
                beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
                # Linear weights
                gamma0 = 0.1
                gamma1 = 0.6
                gamma2 = 0.3
                # Nonlinear weights
                alpha0 = gamma0 / (eps + beta0)**2
                alpha1 = gamma1 / (eps + beta1)**2
                alpha2 = gamma2 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                # Candidate stencils
                p0 = (1/3)*v[0] - (7/6)*v[1] + (11/6)*v[2]
                p1 = -(1/6)*v[1] + (5/6)*v[2] + (1/3)*v[3]
                p2 = (1/3)*v[2] + (5/6)*v[3] - (1/6)*v[4]
                fluxes[i] = w0*p0 + w1*p1 + w2*p2
        else:
            # Left-going (upwind right)
            for i in range(Nx+1):
                # stencil: u_{i+2}, u_{i+1}, u_{i}, u_{i-1}, u_{i-2}
                v = u_ext[i+4:i-1:-1]  # reversed
                # Smoothness indicators (beta)
                beta0 = (13/12)*(v[0]-2*v[1]+v[2])**2 + (1/4)*(v[0]-4*v[1]+3*v[2])**2
                beta1 = (13/12)*(v[1]-2*v[2]+v[3])**2 + (1/4)*(v[1]-v[3])**2
                beta2 = (13/12)*(v[2]-2*v[3]+v[4])**2 + (1/4)*(3*v[2]-4*v[3]+v[4])**2
                # Linear weights
                gamma0 = 0.1
                gamma1 = 0.6
                gamma2 = 0.3
                # Nonlinear weights
                alpha0 = gamma0 / (eps + beta0)**2
                alpha1 = gamma1 / (eps + beta1)**2
                alpha2 = gamma2 / (eps + beta2)**2
                alpha_sum = alpha0 + alpha1 + alpha2
                w0 = alpha0 / alpha_sum
                w1 = alpha1 / alpha_sum
                w2 = alpha2 / alpha_sum
                # Candidate stencils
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
        # Lax-Friedrichs flux splitting
        # f(u) = f^+(u) + f^-(u)
        # f^+(u) = 0.5*(f(u) + a*u), f^-(u) = 0.5*(f(u) - a*u)
        # a = max|f'(u)| over all u in domain
        a = np.max(np.abs(flux_prime(u)))
        f_plus = 0.5 * (flux(u) + a * u)
        f_minus = 0.5 * (flux(u) - a * u)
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
    # Only store final state
    for n in range(Nt):
        # Stage 1
        u0 = u.copy()
        u_ext = np.pad(u, (3,3), mode='edge')
        u_ext = apply_outflow_bc(u_ext)
        flux_iface = compute_numerical_flux(u_ext[3:-3])
        rhs = -(flux_iface[1:] - flux_iface[:-1]) / dx
        u1 = u + dt * rhs
        # Apply BC
        u1_ext = np.pad(u1, (3,3), mode='edge')
        u1_ext = apply_outflow_bc(u1_ext)
        # Stage 2
        flux_iface = compute_numerical_flux(u1_ext[3:-3])
        rhs = -(flux_iface[1:] - flux_iface[:-1]) / dx
        u2 = 0.75 * u + 0.25 * (u1 + dt * rhs)
        # Apply BC
        u2_ext = np.pad(u2, (3,3), mode='edge')
        u2_ext = apply_outflow_bc(u2_ext)
        # Stage 3
        flux_iface = compute_numerical_flux(u2_ext[3:-3])
        rhs = -(flux_iface[1:] - flux_iface[:-1]) / dx
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * rhs)
        # Apply BC
        u_ext = np.pad(u, (3,3), mode='edge')
        u_ext = apply_outflow_bc(u_ext)
        # No time-history storage

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + (f(u))_x ≈ (f(u)_{i+1/2} - f(u)_{i-1/2})/dx
    # For u_t, use backward difference if possible
    u_final = u.copy()
    u_ext = np.pad(u_final, (3,3), mode='edge')
    u_ext = apply_outflow_bc(u_ext)
    flux_iface = compute_numerical_flux(u_ext[3:-3])
    residual = (flux_iface[1:] - flux_iface[:-1]) / dx
    # For time-dependent, residual = u_t + (f(u))_x ≈ (u^n - u^{n-1})/dt + (f(u))_x
    # But since only final state is available, just return the spatial residual

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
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
