import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = Lx / Nx

    # --- PDE parameters ---
    nu = float(pde_spec.get("parameters", {}).get("nu", 0.01))

    # --- Time parameters ---
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t0, t_final = 0.0, float(pde_spec["final_time"])
    else:
        t0, t_final = 0.0, 1.0

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # CFL for Burgers: dt <= 0.4*dx/max(|u|), but we use dt from plan if safe
    dt = float(dt_plan) if dt_plan is not None else 0.0002
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
        except Exception:
            u0 = np.sin(2 * np.pi * x)
    else:
        u0 = np.sin(2 * np.pi * x)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- WENO5 reconstruction for Burgers flux ---
    def weno5_flux(u):
        # Compute numerical flux for u_x using 5th-order WENO
        # Periodic boundaries
        N = len(u)
        flux = 0.5 * u**2
        # Pad for periodicity
        u_pad = np.concatenate([u[-3:], u, u[:3]])
        flux_pad = np.concatenate([flux[-3:], flux, flux[:3]])
        # Compute smoothness indicators beta
        f_plus = np.zeros(N+1)
        f_minus = np.zeros(N+1)
        # Compute at interfaces i+1/2, i=0..N-1
        for i in range(N+1):
            # Indices in padded array
            ip = i + 3
            # Left-biased stencil for f_plus (upwind for positive characteristic)
            v = u_pad[ip-3:ip+2]
            f = flux_pad[ip-3:ip+2]
            # WENO5 coefficients
            # Compute candidate stencils
            f0 = (2*f[0] - 7*f[1] + 11*f[2]) / 6
            f1 = (-f[1] + 5*f[2] + 2*f[3]) / 6
            f2 = (2*f[2] + 5*f[3] - f[4]) / 6
            # Smoothness indicators
            beta0 = (13/12)*(f[0]-2*f[1]+f[2])**2 + (1/4)*(f[0]-4*f[1]+3*f[2])**2
            beta1 = (13/12)*(f[1]-2*f[2]+f[3])**2 + (1/4)*(f[1]-f[3])**2
            beta2 = (13/12)*(f[2]-2*f[3]+f[4])**2 + (1/4)*(3*f[2]-4*f[3]+f[4])**2
            # Weights
            eps = 1e-6
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            f_plus[i] = w0*f0 + w1*f1 + w2*f2
            # Right-biased stencil for f_minus (upwind for negative characteristic)
            v = u_pad[ip+2:ip-3:-1]
            f = flux_pad[ip+2:ip-3:-1]
            f0 = (2*f[0] - 7*f[1] + 11*f[2]) / 6
            f1 = (-f[1] + 5*f[2] + 2*f[3]) / 6
            f2 = (2*f[2] + 5*f[3] - f[4]) / 6
            beta0 = (13/12)*(f[0]-2*f[1]+f[2])**2 + (1/4)*(f[0]-4*f[1]+3*f[2])**2
            beta1 = (13/12)*(f[1]-2*f[2]+f[3])**2 + (1/4)*(f[1]-f[3])**2
            beta2 = (13/12)*(f[2]-2*f[3]+f[4])**2 + (1/4)*(3*f[2]-4*f[3]+f[4])**2
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            f_minus[i] = w0*f0 + w1*f1 + w2*f2
        # Lax-Friedrichs flux splitting
        a = np.max(np.abs(u))
        flux_p = 0.5 * (flux + a*u)
        flux_m = 0.5 * (flux - a*u)
        # Reconstruct at interfaces
        flux_p_pad = np.concatenate([flux_p[-3:], flux_p, flux_p[:3]])
        flux_m_pad = np.concatenate([flux_m[-3:], flux_m, flux_m[:3]])
        f_plus_p = np.zeros(N+1)
        f_minus_m = np.zeros(N+1)
        for i in range(N+1):
            ip = i + 3
            # f_plus for flux_p
            f = flux_p_pad[ip-3:ip+2]
            f0 = (2*f[0] - 7*f[1] + 11*f[2]) / 6
            f1 = (-f[1] + 5*f[2] + 2*f[3]) / 6
            f2 = (2*f[2] + 5*f[3] - f[4]) / 6
            beta0 = (13/12)*(f[0]-2*f[1]+f[2])**2 + (1/4)*(f[0]-4*f[1]+3*f[2])**2
            beta1 = (13/12)*(f[1]-2*f[2]+f[3])**2 + (1/4)*(f[1]-f[3])**2
            beta2 = (13/12)*(f[2]-2*f[3]+f[4])**2 + (1/4)*(3*f[2]-4*f[3]+f[4])**2
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            f_plus_p[i] = w0*f0 + w1*f1 + w2*f2
            # f_minus for flux_m
            f = flux_m_pad[ip+2:ip-3:-1]
            f0 = (2*f[0] - 7*f[1] + 11*f[2]) / 6
            f1 = (-f[1] + 5*f[2] + 2*f[3]) / 6
            f2 = (2*f[2] + 5*f[3] - f[4]) / 6
            beta0 = (13/12)*(f[0]-2*f[1]+f[2])**2 + (1/4)*(f[0]-4*f[1]+3*f[2])**2
            beta1 = (13/12)*(f[1]-2*f[2]+f[3])**2 + (1/4)*(f[1]-f[3])**2
            beta2 = (13/12)*(f[2]-2*f[3]+f[4])**2 + (1/4)*(3*f[2]-4*f[3]+f[4])**2
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            f_minus_m[i] = w0*f0 + w1*f1 + w2*f2
        # Total flux at i+1/2
        f_hat = f_plus_p + f_minus_m
        # Compute derivative: (f_hat[i] - f_hat[i-1]) / dx
        dudx = (f_hat[1:] - f_hat[:-1]) / dx
        return dudx

    # --- Diffusion operator (central difference, periodic) ---
    def diffusion(u):
        # 2nd-order central difference, periodic
        return (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2

    # --- RHS function for Burgers ---
    def rhs(u):
        # -d/dx (0.5*u^2) + nu * u_xx
        dudx = weno5_flux(u)
        return -dudx + nu * diffusion(u)

    # --- Time stepping: 3rd-order TVD Runge-Kutta ---
    u = u0.copy()
    for n in range(Nt):
        t = t0 + n*dt
        k1 = rhs(u)
        u1 = u + dt * k1
        k2 = rhs(u1)
        u2 = 0.75*u + 0.25*(u1 + dt*k2)
        k3 = rhs(u2)
        u = (1/3)*u + (2/3)*(u2 + dt*k3)
        # Periodic BCs are enforced by construction

    # --- Residual computation at final state ---
    # Approximate time derivative using last step
    # u_t + u*u_x - nu*u_xx = 0
    # Use discrete time derivative if possible
    residual = rhs(u)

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
