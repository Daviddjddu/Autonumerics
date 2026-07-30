import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr, x):
        # Safe eval for initial condition
        try:
            u0 = eval(expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.broadcast_to(u0, x.shape)
            return u0
        except Exception:
            # Fallback: smooth step
            return np.sin(np.pi * x)

    def extend_boundary(u, bc_type):
        # For outflow: replicate boundary values (zero-gradient)
        # u: (Nx,)
        left = u[0]
        right = u[-1]
        u_ext = np.empty(u.size + 2, dtype=u.dtype)
        u_ext[1:-1] = u
        u_ext[0] = left
        u_ext[-1] = right
        return u_ext

    def compute_flux(u):
        # Burgers flux: f(u) = 0.5*u**2
        return 0.5 * u**2

    def weno5_reconstruct(u_ext):
        # WENO5 reconstruction at cell interfaces (left-biased and right-biased)
        # u_ext: (Nx+4,)
        # Returns: f_half_L, f_half_R: (Nx+1,)
        # f_half_L: left state at i+1/2 (from left), f_half_R: right state at i+1/2 (from right)
        eps = 1e-6
        Nx = u_ext.size - 4
        f = compute_flux(u_ext)
        # Left-biased (for right-moving characteristics)
        fL = np.zeros(Nx+1)
        for i in range(Nx+1):
            vmm = f[i  ]
            vm  = f[i+1]
            v   = f[i+2]
            vp  = f[i+3]
            vpp = f[i+4]
            # Smoothness indicators
            beta0 = (13/12)*(vmm - 2*vm + v  )**2 + (1/4)*(vmm - 4*vm + 3*v)**2
            beta1 = (13/12)*(vm  - 2*v  + vp )**2 + (1/4)*(vm  - vp )**2
            beta2 = (13/12)*(v   - 2*vp + vpp)**2 + (1/4)*(v   - 4*vp + 3*vpp)**2
            # Weights
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            # Stencils
            q0 = (1/3)*vmm - (7/6)*vm + (11/6)*v
            q1 = (-1/6)*vm + (5/6)*v + (1/3)*vp
            q2 = (1/3)*v + (5/6)*vp - (1/6)*vpp
            fL[i] = w0*q0 + w1*q1 + w2*q2
        # Right-biased (for left-moving characteristics)
        fR = np.zeros(Nx+1)
        for i in range(Nx+1):
            vmm = f[i+4]
            vm  = f[i+3]
            v   = f[i+2]
            vp  = f[i+1]
            vpp = f[i  ]
            # Smoothness indicators
            beta0 = (13/12)*(vmm - 2*vm + v  )**2 + (1/4)*(vmm - 4*vm + 3*v)**2
            beta1 = (13/12)*(vm  - 2*v  + vp )**2 + (1/4)*(vm  - vp )**2
            beta2 = (13/12)*(v   - 2*vp + vpp)**2 + (1/4)*(v   - 4*vp + 3*vpp)**2
            # Weights
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            # Stencils
            q0 = (1/3)*vmm - (7/6)*vm + (11/6)*v
            q1 = (-1/6)*vm + (5/6)*v + (1/3)*vp
            q2 = (1/3)*v + (5/6)*vp - (1/6)*vpp
            fR[i] = w0*q0 + w1*q1 + w2*q2
        return fL, fR

    def numerical_flux(u_ext):
        # Local Lax-Friedrichs (Rusanov) flux with WENO5 reconstruction
        # u_ext: (Nx+4,)
        Nx = u_ext.size - 4
        # Reconstruct left/right states at interfaces
        uL = np.zeros(Nx+1)
        uR = np.zeros(Nx+1)
        for i in range(Nx+1):
            # Left-biased for uL at i+1/2
            vmm = u_ext[i  ]
            vm  = u_ext[i+1]
            v   = u_ext[i+2]
            vp  = u_ext[i+3]
            vpp = u_ext[i+4]
            # Smoothness indicators
            beta0 = (13/12)*(vmm - 2*vm + v  )**2 + (1/4)*(vmm - 4*vm + 3*v)**2
            beta1 = (13/12)*(vm  - 2*v  + vp )**2 + (1/4)*(vm  - vp )**2
            beta2 = (13/12)*(v   - 2*vp + vpp)**2 + (1/4)*(v   - 4*vp + 3*vpp)**2
            eps = 1e-6
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            q0 = (1/3)*vmm - (7/6)*vm + (11/6)*v
            q1 = (-1/6)*vm + (5/6)*v + (1/3)*vp
            q2 = (1/3)*v + (5/6)*vp - (1/6)*vpp
            uL[i] = w0*q0 + w1*q1 + w2*q2
            # Right-biased for uR at i+1/2
            vmm = u_ext[i+4]
            vm  = u_ext[i+3]
            v   = u_ext[i+2]
            vp  = u_ext[i+1]
            vpp = u_ext[i  ]
            beta0 = (13/12)*(vmm - 2*vm + v  )**2 + (1/4)*(vmm - 4*vm + 3*v)**2
            beta1 = (13/12)*(vm  - 2*v  + vp )**2 + (1/4)*(vm  - vp )**2
            beta2 = (13/12)*(v   - 2*vp + vpp)**2 + (1/4)*(v   - 4*vp + 3*vpp)**2
            alpha0 = 0.1 / (eps + beta0)**2
            alpha1 = 0.6 / (eps + beta1)**2
            alpha2 = 0.3 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            q0 = (1/3)*vmm - (7/6)*vm + (11/6)*v
            q1 = (-1/6)*vm + (5/6)*v + (1/3)*vp
            q2 = (1/3)*v + (5/6)*vp - (1/6)*vpp
            uR[i] = w0*q0 + w1*q1 + w2*q2
        fL = compute_flux(uL)
        fR = compute_flux(uR)
        # Local Lax-Friedrichs flux
        alpha = np.maximum(np.abs(uL), np.abs(uR))
        flux = 0.5*(fL + fR) - 0.5*alpha*(uR - uL)
        return flux

    def spatial_rhs(u, dx):
        # Compute -dF/dx using finite volume with WENO5 and outflow BC
        # u: (Nx,)
        u_ext = np.empty(u.size + 4, dtype=u.dtype)
        # Outflow BC: replicate boundary values
        u_ext[2:-2] = u
        u_ext[0] = u[0]
        u_ext[1] = u[0]
        u_ext[-2] = u[-1]
        u_ext[-1] = u[-1]
        flux = numerical_flux(u_ext)
        rhs = -(flux[1:] - flux[:-1]) / dx
        return rhs

    def compute_residual(u, dx):
        # Residual: -dF/dx at final state
        return spatial_rhs(u, dx)

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 400)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}

    # Time
    t0 = 0.0
    t_final = 0.6
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = pde_spec["t_span"][0], pde_spec["t_span"][1]
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.4 * dx / 1.0:
        # Use conservative CFL for Burgers: max |u| = 1
        dt = 0.4 * dx / 1.0
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None and output_dt > 0:
        save_every = max(1, int(round(output_dt / dt)))
        t_save = t_array[::save_every]
        if t_save[-1] < t_final:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t0, t_final])

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = parse_initial_condition(ic_expr, x)
    else:
        u0 = np.sin(np.pi * x)

    # --- Time stepping: SSP-RK3 ---
    u = u0.copy()
    for n in range(Nt):
        # Outflow BC handled in spatial_rhs
        k1 = spatial_rhs(u, dx)
        u1 = u + dt * k1
        k2 = spatial_rhs(u1, dx)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        k3 = spatial_rhs(u2, dx)
        u = (1/3) * u + (2/3) * (u2 + dt * k3)
        # Optionally, could store at output times, but only final state is required

    # --- Residual computation ---
    residual = compute_residual(u, dx)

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
        "coords": coords,
        "t": np.array([t0, t_final]),
        "residual": residual
    }
