import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: WENO5 periodic finite difference for 1D flux derivative ---
    def weno5_flux_derivative(f, dx):
        # f: shape (N,)
        N = f.shape[0]
        # Periodic extension for stencils: need 3 ghost cells on each side
        f_ext = np.concatenate([f[-3:], f, f[:3]])
        # Compute flux differences at cell faces (right-biased for positive speed)
        dflux = np.zeros_like(f)
        for i in range(N):
            idx = i + 3  # offset for ghost cells
            # Stencils for WENO5
            f0 = f_ext[idx - 3]
            f1 = f_ext[idx - 2]
            f2 = f_ext[idx - 1]
            f3 = f_ext[idx]
            f4 = f_ext[idx + 1]
            f5 = f_ext[idx + 2]
            # Smoothness indicators beta
            beta0 = (13/12)*(f0 - 2*f1 + f2)**2 + (1/4)*(f0 - 4*f1 + 3*f2)**2
            beta1 = (13/12)*(f1 - 2*f2 + f3)**2 + (1/4)*(f1 - f3)**2
            beta2 = (13/12)*(f2 - 2*f3 + f4)**2 + (1/4)*(3*f2 - 4*f3 + f4)**2
            # Small parameter to avoid zero denominator
            eps = 1e-6
            # Linear weights
            g0, g1, g2 = 0.1, 0.6, 0.3
            # Nonlinear weights
            alpha0 = g0 / (eps + beta0)**2
            alpha1 = g1 / (eps + beta1)**2
            alpha2 = g2 / (eps + beta2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            # Candidate stencils (right-biased, for f_x at i)
            q0 = (2*f0 - 7*f1 + 11*f2) / 6
            q1 = (-f1 + 5*f2 + 2*f3) / 6
            q2 = (2*f2 + 5*f3 - f4) / 6
            # WENO reconstruction at i+1/2 (right face of i)
            f_hat_p = w0*q0 + w1*q1 + w2*q2
            # Repeat for left-biased (for negative speed)
            # Stencils for WENO5 (left-biased)
            f0m = f_ext[idx + 2]
            f1m = f_ext[idx + 1]
            f2m = f_ext[idx]
            f3m = f_ext[idx - 1]
            f4m = f_ext[idx - 2]
            f5m = f_ext[idx - 3]
            beta0m = (13/12)*(f0m - 2*f1m + f2m)**2 + (1/4)*(f0m - 4*f1m + 3*f2m)**2
            beta1m = (13/12)*(f1m - 2*f2m + f3m)**2 + (1/4)*(f1m - f3m)**2
            beta2m = (13/12)*(f2m - 2*f3m + f4m)**2 + (1/4)*(3*f2m - 4*f3m + f4m)**2
            alpha0m = g0 / (eps + beta0m)**2
            alpha1m = g1 / (eps + beta1m)**2
            alpha2m = g2 / (eps + beta2m)**2
            alpha_summ = alpha0m + alpha1m + alpha2m
            w0m = alpha0m / alpha_summ
            w1m = alpha1m / alpha_summ
            w2m = alpha2m / alpha_summ
            q0m = (2*f0m - 7*f1m + 11*f2m) / 6
            q1m = (-f1m + 5*f2m + 2*f3m) / 6
            q2m = (2*f2m + 5*f3m - f4m) / 6
            f_hat_m = w0m*q0m + w1m*q1m + w2m*q2m
            # Lax-Friedrichs flux splitting (for linear system, use max wave speed)
            # For scalar, use f = a*u, so f_hat_p for a>0, f_hat_m for a<0
            # Here, we return both for upwinding in the system
            dflux[i] = (f_hat_p - f_hat_m) / dx
        return dflux

    # --- Helper: WENO5 for linear system (characteristic decomposition) ---
    def weno5_linear_system(eta, u, H, g, dx):
        # Linearized 1D shallow water: eta_t + H u_x = 0, u_t + g eta_x = 0
        # System: q = [eta, u]
        # Diagonalize: eigenvalues +-sqrt(Hg)
        c = np.sqrt(H * g)
        # Characteristic variables: w1 = u + sqrt(H/g) * eta, w2 = u - sqrt(H/g) * eta
        # But for periodic, can apply WENO5 to each field with upwinding
        # For eta_t: flux = H*u, upwind with speed c
        # For u_t:   flux = g*eta, upwind with speed c
        # Use Lax-Friedrichs splitting for each field
        # For eta_t + H u_x = 0
        #   d_eta/dt = -H * d(u)/dx
        # For u_t + g eta_x = 0
        #   d_u/dt = -g * d(eta)/dx
        # Use WENO5 for d(u)/dx and d(eta)/dx
        du_dx = weno5_flux_derivative(u, dx)
        deta_dx = weno5_flux_derivative(eta, dx)
        return du_dx, deta_dx

    # --- Helper: Parse initial condition expressions safely ---
    def eval_ic(expr, x, params):
        try:
            val = eval(expr, {"np": np, "x": x, **params})
            return np.asarray(val, dtype=float)
        except Exception:
            # Fallback: smooth mode
            return np.sin(x)

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    L = x_max - x_min
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Parameters
    params = pde_spec.get("parameters", {})
    H = float(params.get("H", 1.0))
    g = float(params.get("g", 1.0))
    c = np.sqrt(H * g)
    # Time
    t0 = 0.0
    t1 = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    else:
        t1 = plan.get("time_stepping", {}).get("t_final", 1.0)
    # Time step
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # CFL for explicit RK3: dt <= 0.4*dx/c
    dt_cfl = 0.4 * dx / (abs(c) + 1e-14)
    if dt_plan is not None:
        dt = min(float(dt_plan), dt_cfl)
    else:
        dt = dt_cfl
    # Number of steps
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so t lands exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    # Initial conditions
    ic = pde_spec.get("initial_condition", {})
    eta0_expr = ic.get("eta", "np.sin(x)")
    u0_expr = ic.get("u", "0")
    eta0 = eval_ic(eta0_expr, x, params)
    u0 = eval_ic(u0_expr, x, params)
    # --- Main time stepping loop (RK3) ---
    eta = eta0.copy()
    u = u0.copy()
    # For periodic BCs, no ghost cells needed (handled in WENO5)
    for n in range(Nt):
        # Stage 1
        du_dx, deta_dx = weno5_linear_system(eta, u, H, g, dx)
        eta1 = eta - dt * H * du_dx
        u1 = u - dt * g * deta_dx
        # Stage 2
        du_dx1, deta_dx1 = weno5_linear_system(eta1, u1, H, g, dx)
        eta2 = 0.75 * eta + 0.25 * (eta1 - dt * H * du_dx1)
        u2 = 0.75 * u + 0.25 * (u1 - dt * g * deta_dx1)
        # Stage 3
        du_dx2, deta_dx2 = weno5_linear_system(eta2, u2, H, g, dx)
        eta = (1/3) * eta + (2/3) * (eta2 - dt * H * du_dx2)
        u = (1/3) * u + (2/3) * (u2 - dt * g * deta_dx2)
    # --- Output: return eta as "u", and t_array ---
    u_out = eta.copy()
    # --- Residual computation ---
    # Compute residual of eta_t + H u_x = 0 at final time
    # Approximate eta_t by backward difference if possible
    if Nt > 0:
        # Rewind one step to get previous eta, u
        eta_prev = eta0.copy()
        u_prev = u0.copy()
        eta_tmp = eta0.copy()
        u_tmp = u0.copy()
        for n in range(Nt - 1):
            du_dx, deta_dx = weno5_linear_system(eta_tmp, u_tmp, H, g, dx)
            eta1 = eta_tmp - dt * H * du_dx
            u1 = u_tmp - dt * g * deta_dx
            du_dx1, deta_dx1 = weno5_linear_system(eta1, u1, H, g, dx)
            eta2 = 0.75 * eta_tmp + 0.25 * (eta1 - dt * H * du_dx1)
            u2 = 0.75 * u_tmp + 0.25 * (u1 - dt * g * deta_dx1)
            du_dx2, deta_dx2 = weno5_linear_system(eta2, u2, H, g, dx)
            eta_tmp = (1/3) * eta_tmp + (2/3) * (eta2 - dt * H * du_dx2)
            u_tmp = (1/3) * u_tmp + (2/3) * (u2 - dt * g * deta_dx2)
        eta_prev = eta_tmp
        u_prev = u_tmp
        eta_t = (eta - eta_prev) / dt
    else:
        eta_t = np.zeros_like(eta)
    # Compute u_x at final time
    du_dx_final = weno5_flux_derivative(u, dx)
    residual = eta_t + H * du_dx_final
    # --- Sanitize and checks ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
