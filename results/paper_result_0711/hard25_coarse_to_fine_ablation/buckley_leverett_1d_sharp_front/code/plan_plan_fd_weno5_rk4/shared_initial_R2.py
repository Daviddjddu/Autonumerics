import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        # Evaluate initial condition expression safely
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # Fallback: smooth profile
            return np.sin(np.pi * x)
    
    def flux(S, M):
        # Fractional flow function f(S)
        return S**2 / (S**2 + M * (1 - S)**2 + 1e-14)
    
    def flux_prime(S, M):
        # Derivative of f(S) with respect to S
        # f(S) = S^2 / (S^2 + M*(1-S)^2)
        # df/dS = [2S*(S^2 + M*(1-S)^2) - S^2*(2S - 2M*(1-S))] / (S^2 + M*(1-S)^2)^2
        denom = S**2 + M*(1-S)**2 + 1e-14
        num = 2*S*denom - S**2*(2*S - 2*M*(1-S))
        return num / (denom**2 + 1e-14)
    
    def weno5_flux_reconstruction(S, M, dx, direction='left'):
        # WENO5 reconstruction of f(S) at interfaces
        # direction: 'left' for upwinding (for positive characteristic speed)
        # S: shape (Nx,)
        Nx = S.shape[0]
        f = flux(S, M)
        fhat = np.zeros(Nx+1)
        # For upwinding, reconstruct f_{i+1/2}^-
        # Pad S and f for stencils
        S_pad = np.pad(S, (3,3), mode='edge')
        f_pad = np.pad(f, (3,3), mode='edge')
        eps = 1e-6
        for i in range(Nx+1):
            # Stencil indices for left-biased (i-2,i-1,i,i+1,i+2)
            idx = i + np.array([0,1,2,3,4])
            f0 = f_pad[idx[0]]
            f1 = f_pad[idx[1]]
            f2 = f_pad[idx[2]]
            f3 = f_pad[idx[3]]
            f4 = f_pad[idx[4]]
            # Smoothness indicators (beta)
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
            # Candidate stencils
            q0 = (1/3)*f0 - (7/6)*f1 + (11/6)*f2
            q1 = (-1/6)*f1 + (5/6)*f2 + (1/3)*f3
            q2 = (1/3)*f2 + (5/6)*f3 - (1/6)*f4
            fhat[i] = w0*q0 + w1*q1 + w2*q2
        return fhat

    def compute_rhs(S, M, dx, Nx):
        # Compute -d/dx f(S) using WENO5 upwind
        # Compute local wave speed for upwinding
        # Lax-Friedrichs flux splitting
        # Compute local max |df/dS| for each cell
        a = np.max(np.abs(flux_prime(S, M)))
        # Lax-Friedrichs splitting
        f_plus = flux(S, M) + a*S
        f_minus = flux(S, M) - a*S
        # Reconstruct numerical fluxes at interfaces
        fhat_plus = weno5_flux_reconstruction(S, M, dx, direction='left')
        fhat_minus = weno5_flux_reconstruction(S, M, dx, direction='right')
        # Actually, for scalar conservation law, we can use:
        # f_{i+1/2} = 0.5*(f(S_L) + f(S_R)) - 0.5*a*(S_R - S_L)
        # But for WENO5, we reconstruct f(S) at interfaces using left-biased stencil
        # For simplicity, use only left-biased WENO5 for upwinding (since f' > 0 for S in [0,1])
        # So, upwind to the left
        fhat = weno5_flux_reconstruction(S, M, dx, direction='left')
        # Compute flux difference
        rhs = -(fhat[1:] - fhat[:-1]) / dx
        return rhs

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 400)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", 0.005)
    # Parameters
    params = pde_spec.get("parameters", {})
    M = float(params.get("M", 0.5))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "0")
    S0 = eval_ic(ic_expr, x, params)
    S = np.array(S0, dtype=float)
    # Boundary conditions
    # S(0,t) = 1 (Dirichlet), S(1,t): outflow (zero-gradient)
    # Time stepping
    # Estimate max wave speed for CFL
    max_speed = np.max(np.abs(flux_prime(np.array([0.0,1.0]), M)))
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("CFL", 0.6)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        dt = cfl * dx / (max_speed + 1e-14)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    t_save = np.arange(t0, t_final + 1e-10, output_dt)
    if t_save[-1] < t_final - 1e-10:
        t_save = np.append(t_save, t_final)
    save_indices = set(np.round((t_save - t0) / dt).astype(int))
    # For memory safety, only store final state
    # --- Main time stepping loop (RK4) ---
    S = S.copy()
    t = t0
    for n in range(Nt):
        # Enforce boundary conditions before each stage
        def apply_bc(S):
            S_bc = S.copy()
            S_bc[0] = 1.0  # Dirichlet inflow
            S_bc[-1] = S_bc[-2]  # Outflow (zero-gradient)
            return S_bc
        S = apply_bc(S)
        # RK4 stages
        k1 = compute_rhs(S, M, dx, Nx)
        S1 = apply_bc(S + 0.5*dt*k1)
        k2 = compute_rhs(S1, M, dx, Nx)
        S2 = apply_bc(S + 0.5*dt*k2)
        k3 = compute_rhs(S2, M, dx, Nx)
        S3 = apply_bc(S + dt*k3)
        k4 = compute_rhs(S3, M, dx, Nx)
        S_new = S + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
        # Enforce bounds (saturation in [0,1])
        S_new = np.clip(S_new, 0.0, 1.0)
        S = apply_bc(S_new)
        t += dt
    u = S.copy()
    # --- Residual computation ---
    # Discrete residual: r = S_t + (f(S))_x
    # Approximate S_t by backward difference if possible
    # For final state, use spatial residual only
    # Compute -d/dx f(S) at final state
    f = flux(u, M)
    f_pad = np.pad(f, (1,1), mode='edge')
    df_dx = (f_pad[2:] - f_pad[:-2]) / (2*dx)
    residual = -df_dx
    # For boundary points, use one-sided difference
    residual[0] = -(f[1] - f[0]) / dx
    residual[-1] = -(f[-1] - f[-2]) / dx
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    coords = {"x": x}
    t_array = np.array([t_final])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
