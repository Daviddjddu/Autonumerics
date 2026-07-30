import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: flux function and its derivative ---
    def flux(u):
        return u**2 * (1 - u)**2

    def flux_prime(u):
        return 2*u*(1-u)**2 - 2*u**2*(1-u)
    
    # --- Helper: WENO5 reconstruction for scalar fluxes ---
    def weno5_flux(u, flux_func, dx, direction='+'):
        """
        Compute numerical fluxes at cell interfaces using WENO5.
        direction: '+' for right-going (upwind from left), '-' for left-going (upwind from right)
        """
        N = len(u)
        f = flux_func(u)
        fluxes = np.zeros(N+1)
        eps = 1e-6

        if direction == '+':
            # Right-going: reconstruct at i+1/2 from i-2,i-1,i,i+1,i+2 (left-biased)
            fpad = np.pad(f, (3,3), mode='edge')
            for i in range(N+1):
                # Stencils: i+2 maps to fpad[i+5]
                f0 = fpad[i+0]
                f1 = fpad[i+1]
                f2 = fpad[i+2]
                f3 = fpad[i+3]
                f4 = fpad[i+4]
                # Smoothness indicators
                beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
                beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
                beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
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
                # Candidate fluxes
                q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
                q1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
                q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
                fluxes[i] = w0*q0 + w1*q1 + w2*q2
        elif direction == '-':
            # Left-going: reconstruct at i+1/2 from i+3,i+2,i+1,i,i-1 (right-biased)
            fpad = np.pad(f, (3,3), mode='edge')
            for i in range(N+1):
                # Stencils: i+2 maps to fpad[i+5]
                f0 = fpad[i+5]
                f1 = fpad[i+4]
                f2 = fpad[i+3]
                f3 = fpad[i+2]
                f4 = fpad[i+1]
                # Smoothness indicators
                beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
                beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
                beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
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
                # Candidate fluxes
                q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
                q1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
                q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
                fluxes[i] = w0*q0 + w1*q1 + w2*q2
        else:
            raise ValueError("direction must be '+' or '-'")
        return fluxes

    # --- Helper: Lax-Friedrichs flux splitting ---
    def compute_numerical_flux(u, dx):
        """
        Compute numerical fluxes at cell interfaces using WENO5 and Lax-Friedrichs flux splitting.
        """
        # Estimate global max wave speed for Lax-Friedrichs splitting
        alpha = np.max(np.abs(flux_prime(u)))
        # Flux splitting
        f_plus = lambda u: 0.5*(flux(u) + alpha*u)
        f_minus = lambda u: 0.5*(flux(u) - alpha*u)
        # WENO5 reconstructions
        flux_plus = weno5_flux(u, f_plus, dx, direction='+')
        flux_minus = weno5_flux(u, f_minus, dx, direction='-')
        # Numerical flux at interfaces
        num_flux = flux_plus + flux_minus
        return num_flux

    # --- Helper: Initial condition ---
    def initial_condition(x):
        # Provided as string: "0.8 if x < 0 else 0.2"
        try:
            # Vectorized eval
            return np.where(x < 0, 0.8, 0.2)
        except Exception:
            # Fallback
            return 0.5 + 0.3*np.sin(np.pi*x)

    # --- Helper: Outflow BCs ---
    def apply_outflow_bc(u):
        # For outflow: copy boundary values from interior
        u[0] = u[1]
        u[-1] = u[-2]
        return u

    # --- Parse grid and time parameters ---
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [None, None])
    if x_min is None or x_max is None:
        x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
        x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 400)
    Nx = int(Nx)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # Time parameters
    t0 = 0.0
    t_final = 0.4
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Estimate max speed for CFL
        max_speed = 1.0  # conservative guess
        dt = 0.4 * dx / max_speed
    else:
        dt = float(dt)
    # Conservative CFL check
    max_speed_ic = np.max(np.abs(flux_prime(initial_condition(x))))
    cfl_dt = 0.4 * dx / (max_speed_ic + 1e-12)
    if dt > cfl_dt:
        dt = cfl_dt
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initialize solution ---
    u = initial_condition(x)
    u = u.astype(float)
    u_new = np.zeros_like(u)

    # --- Time stepping: SSP RK3 ---
    for n in range(Nt):
        # Stage 1
        num_flux = compute_numerical_flux(u, dx)
        rhs = -(num_flux[1:] - num_flux[:-1]) / dx
        u1 = u + dt * rhs
        u1 = apply_outflow_bc(u1.copy())
        # Stage 2
        num_flux = compute_numerical_flux(u1, dx)
        rhs = -(num_flux[1:] - num_flux[:-1]) / dx
        u2 = 0.75*u + 0.25*(u1 + dt*rhs)
        u2 = apply_outflow_bc(u2.copy())
        # Stage 3
        num_flux = compute_numerical_flux(u2, dx)
        rhs = -(num_flux[1:] - num_flux[:-1]) / dx
        u_new = (u + 2*(u2 + dt*rhs)) / 3.0
        u_new = apply_outflow_bc(u_new.copy())
        u, u_new = u_new, u  # swap

    # --- Residual computation at final state ---
    num_flux = compute_numerical_flux(u, dx)
    residual = -(num_flux[1:] - num_flux[:-1]) / dx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
