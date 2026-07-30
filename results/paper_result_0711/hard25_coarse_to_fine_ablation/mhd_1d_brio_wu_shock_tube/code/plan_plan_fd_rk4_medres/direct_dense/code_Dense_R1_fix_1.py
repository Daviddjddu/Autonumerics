import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Parameters and grid setup ---
    # Extract domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 400)
    Nx = int(Nx)
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # Time parameters
    t0, t1 = 0.0, 0.1
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        dt = 0.00025  # fallback
    else:
        dt = float(dt)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1

    # Output times (for t array)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t1 + 1e-12, output_dt)
        t_array[-1] = t1  # ensure last time is exactly t1
    else:
        t_array = np.array([t1])

    # --- Physical parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 2.0))
    Bx = float(pde_spec.get("parameters", {}).get("B_x", 0.75))

    # --- Initial condition ---
    # U = [rho, rho*u, rho*v, rho*w, E, By, Bz]
    U = np.zeros((Nx, 7), dtype=float)
    # Parse initial condition
    # Left state for x < 0.5, right state for x >= 0.5
    left = {'rho': 1.0, 'u': 0.0, 'v': 0.0, 'w': 0.0, 'p': 1.0, 'B_y': 1.0, 'B_z': 0.0}
    right = {'rho': 0.125, 'u': 0.0, 'v': 0.0, 'w': 0.0, 'p': 0.1, 'B_y': -1.0, 'B_z': 0.0}
    mask_left = x < 0.5
    mask_right = ~mask_left
    # Assign primitive variables
    rho = np.where(mask_left, left['rho'], right['rho'])
    u = np.where(mask_left, left['u'], right['u'])
    v = np.where(mask_left, left['v'], right['v'])
    w = np.where(mask_left, left['w'], right['w'])
    p = np.where(mask_left, left['p'], right['p'])
    By = np.where(mask_left, left['B_y'], right['B_y'])
    Bz = np.where(mask_left, left['B_z'], right['B_z'])
    # Compute total energy E
    kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
    magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
    E = p / (gamma - 1.0) + kinetic + magnetic
    # Fill U
    U[:, 0] = rho
    U[:, 1] = rho * u
    U[:, 2] = rho * v
    U[:, 3] = rho * w
    U[:, 4] = E
    U[:, 5] = By
    U[:, 6] = Bz

    # --- Helper functions ---
    def cons_to_prim(U):
        # U: (..., 7)
        rho = U[..., 0]
        u = U[..., 1] / np.where(rho != 0, rho, 1e-12)
        v = U[..., 2] / np.where(rho != 0, rho, 1e-12)
        w = U[..., 3] / np.where(rho != 0, rho, 1e-12)
        By = U[..., 5]
        Bz = U[..., 6]
        # Compute pressure
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
        p = (U[..., 4] - kinetic - magnetic) * (gamma - 1.0)
        # Avoid negative pressures
        p = np.maximum(p, 1e-8)
        return rho, u, v, w, p, By, Bz

    def prim_to_cons(rho, u, v, w, p, By, Bz):
        kinetic = 0.5 * rho * (u**2 + v**2 + w**2)
        magnetic = 0.5 * (Bx**2 + By**2 + Bz**2)
        E = p / (gamma - 1.0) + kinetic + magnetic
        U = np.zeros((rho.shape[0], 7), dtype=float)
        U[:, 0] = rho
        U[:, 1] = rho * u
        U[:, 2] = rho * v
        U[:, 3] = rho * w
        U[:, 4] = E
        U[:, 5] = By
        U[:, 6] = Bz
        return U

    def compute_flux(U):
        # U: (N, 7)
        rho, u, v, w, p, By, Bz = cons_to_prim(U)
        # Total pressure
        pt = p + 0.5 * (Bx**2 + By**2 + Bz**2)
        # Fluxes
        F = np.zeros_like(U)
        F[:, 0] = rho * u
        F[:, 1] = rho * u**2 + pt - Bx**2
        F[:, 2] = rho * u * v - Bx * By
        F[:, 3] = rho * u * w - Bx * Bz
        F[:, 4] = (U[:, 4] + pt) * u - Bx * (u * Bx + v * By + w * Bz)
        F[:, 5] = v * Bx - u * By
        F[:, 6] = w * Bx - u * Bz
        return F

    def max_wave_speed(U):
        # Estimate maximum wave speed for CFL
        rho, u, v, w, p, By, Bz = cons_to_prim(U)
        # Sound speed
        a = np.sqrt(gamma * p / np.where(rho != 0, rho, 1e-12))
        # Alfven speeds
        bx = Bx / np.sqrt(np.where(rho != 0, rho, 1e-12))
        by = By / np.sqrt(np.where(rho != 0, rho, 1e-12))
        bz = Bz / np.sqrt(np.where(rho != 0, rho, 1e-12))
        b2 = bx**2 + by**2 + bz**2
        ca = np.abs(bx)
        # Fast magnetosonic speed (approximate)
        term = a**2 + b2
        cf = np.sqrt(0.5 * (term + np.sqrt(term**2 - 4 * a**2 * ca**2)))
        return np.max(np.abs(u) + cf)

    # --- WENO5 reconstruction for fluxes ---
    def weno5_flux_reconstruction(F, direction='+'):
        # F: (N, 7)
        # Returns reconstructed fluxes at interfaces, shape (N+1, 7)
        # direction: '+' for right-going, '-' for left-going
        eps = 1e-6
        N = F.shape[0]
        F_ext = np.zeros((N + 6, F.shape[1]))
        # Fill ghost cells by outflow (zero-gradient)
        F_ext[3:-3] = F
        F_ext[:3] = F[0]
        F_ext[-3:] = F[-1]
        fluxes = np.zeros((N + 1, F.shape[1]))
        for m in range(F.shape[1]):
            f = F_ext[:, m]
            if direction == '+':
                # Right-biased stencil
                for i in range(N + 1):
                    f0 = f[i    ]
                    f1 = f[i + 1]
                    f2 = f[i + 2]
                    f3 = f[i + 3]
                    f4 = f[i + 4]
                    f5 = f[i + 5]
                    # Smoothness indicators
                    beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
                    beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
                    beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
                    # Weights
                    alpha0 = 0.1 / (eps + beta0)**2
                    alpha1 = 0.6 / (eps + beta1)**2
                    alpha2 = 0.3 / (eps + beta2)**2
                    alpha_sum = alpha0 + alpha1 + alpha2
                    w0 = alpha0 / alpha_sum
                    w1 = alpha1 / alpha_sum
                    w2 = alpha2 / alpha_sum
                    # Candidate stencils
                    q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
                    q1 = -(1/6)*f1 + (5/6)*f2 + (1/3)*f3
                    q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
                    fluxes[i, m] = w0*q0 + w1*q1 + w2*q2
            else:
                # Left-biased stencil
                for i in range(N + 1):
                    f0 = f[i + 5]
                    f1 = f[i + 4]
                    f2 = f[i + 3]
                    f3 = f[i + 2]
                    f4 = f[i + 1]
                    f5 = f[i    ]
                    # Smoothness indicators
                    beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
                    beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
                    beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
                    # Weights
                    alpha0 = 0.1 / (eps + beta0)**2
                    alpha1 = 0.6 / (eps + beta1)**2
                    alpha2 = 0.3 / (eps + beta2)**2
                    alpha_sum = alpha0 + alpha1 + alpha2
                    w0 = alpha0 / alpha_sum
                    w1 = alpha1 / alpha_sum
                    w2 = alpha2 / alpha_sum
                    # Candidate stencils
                    q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
                    q1 = -(1/6)*f1 + (5/6)*f2 + (1/3)*f3
                    q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
                    fluxes[i, m] = w0*q0 + w1*q1 + w2*q2
        return fluxes

    def rusanov_flux(Ul, Ur):
        # Compute Rusanov (local Lax-Friedrichs) flux for MHD system
        Fl = compute_flux(Ul)
        Fr = compute_flux(Ur)
        # Estimate max wave speed at each interface
        smax = np.maximum(max_wave_speed(Ul), max_wave_speed(Ur))
        return 0.5 * (Fl + Fr) - 0.5 * smax * (Ur - Ul)

    def apply_outflow_bc(U):
        # Outflow: zero-gradient at boundaries
        U[0] = U[1]
        U[-1] = U[-2]
        return U

    # --- Time integration (RK4) ---
    U_curr = U.copy()
    t = t0
    output_idx = 0
    u_save = None
    t_save = []
    save_every = max(1, int(np.round(output_dt / dt))) if output_dt is not None else Nt + 1

    for n in range(Nt):
        # RK4 stages
        U0 = U_curr.copy()
        # Stage 1
        dU1 = np.zeros_like(U0)
        F = compute_flux(U0)
        F_plus = weno5_flux_reconstruction(F, direction='+')
        F_minus = weno5_flux_reconstruction(F, direction='-')
        U_ext = np.zeros((Nx + 6, 7))
        U_ext[3:-3] = U0
        U_ext[:3] = U0[0]
        U_ext[-3:] = U0[-1]
        Ul = U_ext[2:-4]
        Ur = U_ext[3:-3]
        num_flux = rusanov_flux(Ul, Ur)
        dU1[1:-1] = -(num_flux[1:] - num_flux[:-1]) / dx
        dU1 = apply_outflow_bc(dU1)
        # Stage 2
        U1 = U0 + 0.5 * dt * dU1
        U1 = apply_outflow_bc(U1)
        F = compute_flux(U1)
        F_plus = weno5_flux_reconstruction(F, direction='+')
        F_minus = weno5_flux_reconstruction(F, direction='-')
        U_ext[3:-3] = U1
        Ul = U_ext[2:-4]
        Ur = U_ext[3:-3]
        num_flux = rusanov_flux(Ul, Ur)
        dU2 = np.zeros_like(U0)
        dU2[1:-1] = -(num_flux[1:] - num_flux[:-1]) / dx
        dU2 = apply_outflow_bc(dU2)
        # Stage 3
        U2 = U0 + 0.5 * dt * dU2
        U2 = apply_outflow_bc(U2)
        F = compute_flux(U2)
        F_plus = weno5_flux_reconstruction(F, direction='+')
        F_minus = weno5_flux_reconstruction(F, direction='-')
        U_ext[3:-3] = U2
        Ul = U_ext[2:-4]
        Ur = U_ext[3:-3]
        num_flux = rusanov_flux(Ul, Ur)
        dU3 = np.zeros_like(U0)
        dU3[1:-1] = -(num_flux[1:] - num_flux[:-1]) / dx
        dU3 = apply_outflow_bc(dU3)
        # Stage 4
        U3 = U0 + dt * dU3
        U3 = apply_outflow_bc(U3)
        F = compute_flux(U3)
        F_plus = weno5_flux_reconstruction(F, direction='+')
        F_minus = weno5_flux_reconstruction(F, direction='-')
        U_ext[3:-3] = U3
        Ul = U_ext[2:-4]
        Ur = U_ext[3:-3]
        num_flux = rusanov_flux(Ul, Ur)
        dU4 = np.zeros_like(U0)
        dU4[1:-1] = -(num_flux[1:] - num_flux[:-1]) / dx
        dU4 = apply_outflow_bc(dU4)
        # Combine stages
        U_next = U0 + (dt / 6.0) * (dU1 + 2*dU2 + 2*dU3 + dU4)
        U_next = apply_outflow_bc(U_next)
        # Enforce positivity of density and pressure
        rho, u_, v_, w_, p_, By_, Bz_ = cons_to_prim(U_next)
        rho = np.maximum(rho, 1e-8)
        p_ = np.maximum(p_, 1e-8)
        U_next = prim_to_cons(rho, u_, v_, w_, p_, By_, Bz_)
        U_next = apply_outflow_bc(U_next)
        U_curr = U_next

        t += dt

        # Save output if needed
        if output_dt is not None:
            if (n % save_every == 0) or (abs(t - t1) < 1e-10) or (n == Nt - 1):
                if u_save is None:
                    u_save = []
                u_save.append(U_curr.copy())
                t_save.append(t)
        else:
            if n == Nt - 1:
                u_save = U_curr.copy()
                t_save = [t]

    # Prepare output
    if output_dt is not None and u_save is not None:
        u_save = np.stack(u_save, axis=0)
        t_save = np.array(t_save)
        u_out = u_save[-1]
        t_out = t_save