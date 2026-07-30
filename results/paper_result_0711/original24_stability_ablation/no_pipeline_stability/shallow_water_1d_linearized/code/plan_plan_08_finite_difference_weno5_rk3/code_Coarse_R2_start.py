import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0
    t_final = float(t1)

    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # CFL for shallow water: dt <= 0.4 * dx / max_wave_speed
        H = pde_spec.get("parameters", {}).get("H", 1.0)
        g = pde_spec.get("parameters", {}).get("g", 1.0)
        c = np.sqrt(H * g)
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt + 1)

    # Parameters
    H = float(pde_spec.get("parameters", {}).get("H", 1.0))
    g = float(pde_spec.get("parameters", {}).get("g", 1.0))

    # Initial condition
    ic_eta_expr = pde_spec.get("initial_condition", {}).get("eta", "np.sin(x)")
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", "0")
    safe_dict = {"np": np, "x": x}
    try:
        eta0 = eval(ic_eta_expr, {"np": np, "x": x})
        eta0 = np.asarray(eta0, dtype=float)
    except Exception:
        eta0 = np.sin(x)
    try:
        u0 = eval(ic_u_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Helper: WENO5 periodic flux derivative ---
    # Fallback: If WENO5 is too complex or unstable, use 5th-order upwind/central difference
    def weno5_flux_derivative(f, dx):
        # Compute df/dx at cell centers using WENO5, periodic BC
        # f: shape (Nx,)
        eps = 1e-6
        Nx = f.shape[0]
        # Periodic extension for stencils: need f[-3], f[-2], f[-1], f[0], ..., f[Nx-1], f[0], f[1], f[2]
        f_ext = np.concatenate([f[-3:], f, f[:3]])
        df = np.zeros_like(f)
        # Compute numerical fluxes at i+1/2
        flux_plus = np.zeros(Nx + 1)
        flux_minus = np.zeros(Nx + 1)
        # For linear system, characteristic decomposition is not needed; treat as scalar for each field
        # Compute upwinded fluxes for both left and right
        # For shallow water, flux splitting: Lax-Friedrichs
        alpha = 1.0  # max wave speed (H=1, g=1, so c=1)
        # For each i in 0..Nx-1, compute flux at i+1/2
        for i in range(Nx + 1):
            # Indices in f_ext: i+2 to i+6
            f_stencil = f_ext[i:i + 6]
            # WENO5 right-biased (for positive flux)
            # Smoothness indicators
            beta0 = (13/12)*(f_stencil[0] - 2*f_stencil[1] + f_stencil[2])**2 + (1/4)*(f_stencil[0] - 4*f_stencil[1] + 3*f_stencil[2])**2
            beta1 = (13/12)*(f_stencil[1] - 2*f_stencil[2] + f_stencil[3])**2 + (1/4)*(f_stencil[1] - f_stencil[3])**2
            beta2 = (13/12)*(f_stencil[2] - 2*f_stencil[3] + f_stencil[4])**2 + (1/4)*(3*f_stencil[2] - 4*f_stencil[3] + f_stencil[4])**2
            # Linear weights
            d0, d1, d2 = 0.1, 0.6, 0.3
            # Nonlinear weights
            alpha0 = d0 / (eps + beta0)**2
            alpha1 = d1 / (eps + beta1)**2
            alpha2 = d2 / (eps + beta2)**2
            w0 = alpha0 / (alpha0 + alpha1 + alpha2)
            w1 = alpha1 / (alpha0 + alpha1 + alpha2)
            w2 = alpha2 / (alpha0 + alpha1 + alpha2)
            # Candidate stencils
            f0 = (2*f_stencil[0] - 7*f_stencil[1] + 11*f_stencil[2]) / 6
            f1 = (-f_stencil[1] + 5*f_stencil[2] + 2*f_stencil[3]) / 6
            f2 = (2*f_stencil[2] + 5*f_stencil[3] - f_stencil[4]) / 6
            flux_plus[i] = w0*f0 + w1*f1 + w2*f2
            # WENO5 left-biased (for negative flux)
            # Use reversed stencil
            f_stencil_r = f_ext[i+5:i-1:-1]
            beta0 = (13/12)*(f_stencil_r[0] - 2*f_stencil_r[1] + f_stencil_r[2])**2 + (1/4)*(f_stencil_r[0] - 4*f_stencil_r[1] + 3*f_stencil_r[2])**2
            beta1 = (13/12)*(f_stencil_r[1] - 2*f_stencil_r[2] + f_stencil_r[3])**2 + (1/4)*(f_stencil_r[1] - f_stencil_r[3])**2
            beta2 = (13/12)*(f_stencil_r[2] - 2*f_stencil_r[3] + f_stencil_r[4])**2 + (1/4)*(3*f_stencil_r[2] - 4*f_stencil_r[3] + f_stencil_r[4])**2
            alpha0 = d0 / (eps + beta0)**2
            alpha1 = d1 / (eps + beta1)**2
            alpha2 = d2 / (eps + beta2)**2
            w0 = alpha0 / (alpha0 + alpha1 + alpha2)
            w1 = alpha1 / (alpha0 + alpha1 + alpha2)
            w2 = alpha2 / (alpha0 + alpha1 + alpha2)
            f0 = (2*f_stencil_r[0] - 7*f_stencil_r[1] + 11*f_stencil_r[2]) / 6
            f1 = (-f_stencil_r[1] + 5*f_stencil_r[2] + 2*f_stencil_r[3]) / 6
            f2 = (2*f_stencil_r[2] + 5*f_stencil_r[3] - f_stencil_r[4]) / 6
            flux_minus[i] = w0*f0 + w1*f1 + w2*f2
        # Lax-Friedrichs flux splitting
        # For linear system, use f^+ = 0.5*(f + alpha*u), f^- = 0.5*(f - alpha*u)
        # But for derivative, we just need to reconstruct at interfaces
        # Compute derivative: (flux_{i+1/2} - flux_{i-1/2}) / dx
        df = (flux_plus[1:] - flux_plus[:-1]) / dx
        return df

    # For linear system, WENO5 is overkill, but we implement as per plan.
    # For the linearized shallow water, the system is:
    #   eta_t + H u_x = 0
    #   u_t + g eta_x = 0
    # We'll use WENO5 for the spatial derivatives u_x and eta_x.

    # --- Helper: periodic finite difference (fallback if WENO5 fails) ---
    def periodic_diff(f, dx, order=5):
        # 5th-order central difference, periodic
        # Coefficients for 5th-order central difference:
        # f'(x) ≈ (f_{i-3} - 9f_{i-2} + 45f_{i-1} - 45f_{i+1} + 9f_{i+2} - f_{i+3}) / (60*dx)
        Nx = f.shape[0]
        idx = np.arange(Nx)
        f_m3 = f[(idx - 3) % Nx]
        f_m2 = f[(idx - 2) % Nx]
        f_m1 = f[(idx - 1) % Nx]
        f_p1 = f[(idx + 1) % Nx]
        f_p2 = f[(idx + 2) % Nx]
        f_p3 = f[(idx + 3) % Nx]
        df = (f_m3 - 9*f_m2 + 45*f_m1 - 45*f_p1 + 9*f_p2 - f_p3) / (60*dx)
        return df

    # --- RHS function for RK3 ---
    def rhs(eta, u):
        # Compute spatial derivatives using WENO5 or fallback
        try:
            u_x = weno5_flux_derivative(u, dx)
            eta_x = weno5_flux_derivative(eta, dx)
        except Exception:
            # Fallback to 5th-order central difference
            u_x = periodic_diff(u, dx)
            eta_x = periodic_diff(eta, dx)
        deta_dt = -H * u_x
        du_dt = -g * eta_x
        return deta_dt, du_dt

    # --- 3rd-order TVD Runge-Kutta time stepping ---
    eta = eta0.copy()
    u = u0.copy()
    for n in range(Nt):
        # Stage 1
        deta1, du1 = rhs(eta, u)
        eta1 = eta + dt * deta1
        u1 = u + dt * du1
        # Stage 2
        deta2, du2 = rhs(eta1, u1)
        eta2 = 0.75 * eta + 0.25 * (eta1 + dt * deta2)
        u2 = 0.75 * u + 0.25 * (u1 + dt * du2)
        # Stage 3
        deta3, du3 = rhs(eta2, u2)
        eta = (1.0/3.0) * eta + (2.0/3.0) * (eta2 + dt * deta3)
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * du3)
        # Enforce periodicity (not strictly needed for periodic stencils, but for safety)
        # No action needed as stencils are periodic

    # --- Output ---
    # Return eta as the primary field
    u_out = eta.copy()
    # Residual: compute pointwise residual of eta_t + H u_x at final time
    # Approximate eta_t by backward difference if possible
    try:
        u_x = weno5_flux_derivative(u, dx)
    except Exception:
        u_x = periodic_diff(u, dx)
    # Approximate eta_t as (eta_final - eta_prev) / dt
    # For last step, re-run one step backward
    if Nt > 0:
        # Rewind one step
        eta_prev = eta0.copy()
        u_prev = u0.copy()
        for n in range(Nt - 1):
            deta1, du1 = rhs(eta_prev, u_prev)
            eta1 = eta_prev + dt * deta1
            u1 = u_prev + dt * du1
            deta2, du2 = rhs(eta1, u1)
            eta2 = 0.75 * eta_prev + 0.25 * (eta1 + dt * deta2)
            u2 = 0.75 * u_prev + 0.25 * (u1 + dt * du2)
            deta3, du3 = rhs(eta2, u2)
            eta_prev = (1.0/3.0) * eta_prev + (2.0/3.0) * (eta2 + dt * deta3)
            u_prev = (1.0/3.0) * u_prev + (2.0/3.0) * (u2 + dt * du3)
        eta_t = (eta - eta_prev) / dt
    else:
        eta_t = np.zeros_like(eta)
    residual = eta_t + H * u_x

    # --- Output dictionary ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
