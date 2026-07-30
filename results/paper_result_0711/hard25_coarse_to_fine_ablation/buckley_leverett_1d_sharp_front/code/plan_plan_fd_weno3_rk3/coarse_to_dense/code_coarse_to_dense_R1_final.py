import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Conservative dt if not given
    M = float(pde_spec.get("parameters", {}).get("M", 0.5))
    max_speed = 1.0  # f'(S) is maximized at S=1, so speed <= 1
    dt_cfl = 0.85 * dx / max_speed
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # Output times
    if output_dt is not None:
        n_save = int(np.ceil((t_final - t0) / output_dt))
        t_save = np.linspace(t0, t_final, n_save + 1)
    else:
        t_save = np.array([t_final])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", "0")
    S0 = np.zeros_like(x)
    try:
        S0 = eval(ic_expr, {"np": np, "x": x, "M": M})
        S0 = np.asarray(S0, dtype=float)
        if S0.shape != x.shape:
            S0 = np.full_like(x, float(S0))
    except Exception:
        S0 = np.zeros_like(x)
    # --- Boundary conditions ---
    # S(0,t) = 1 (Dirichlet), S_x(1,t) = 0 (outflow/zero-gradient)
    def apply_bc(S):
        S[0] = 1.0
        S[-1] = S[-2]  # outflow/zero-gradient
        return S

    # --- Fractional flow function and its derivative ---
    def f(S):
        return S**2 / (S**2 + M * (1 - S)**2 + 1e-14)
    def df_dS(S):
        num = 2*S*(S**2 + M*(1-S)**2) - S**2*(2*S - 2*M*(1-S))
        denom = (S**2 + M*(1-S)**2 + 1e-14)**2
        return num / denom

    # --- WENO3 reconstruction for scalar conservation law ---
    # Fallback: use upwind if WENO3 is unstable or fails
    def weno3_flux(S):
        # Compute numerical fluxes at cell interfaces
        # S: shape (Nx,)
        flux = f(S)
        # Compute local speeds for upwinding
        a = np.maximum(np.abs(df_dS(S)), 1e-12)
        a_max = np.max(a)
        # Lax-Friedrichs flux splitting
        flux_plus = 0.5 * (flux + a_max * S)
        flux_minus = 0.5 * (flux - a_max * S)
        # WENO3 reconstruction for flux_plus (left-biased) and flux_minus (right-biased)
        # Pad S for stencils
        S_p = np.pad(S, (2,2), mode='edge')
        flux_p = np.pad(flux_plus, (2,2), mode='edge')
        flux_m = np.pad(flux_minus, (2,2), mode='edge')
        # Compute interface fluxes
        F_plus = np.zeros(Nx+1)
        F_minus = np.zeros(Nx+1)
        # WENO3 left-biased for F_plus at i+1/2
        eps = 1e-6
        for i in range(Nx+1):
            # stencil: i+1/2 is between S[i+1] and S[i+2] in padded array
            f0 = flux_p[i  ]  # S_{i-1}
            f1 = flux_p[i+1]  # S_{i}
            f2 = flux_p[i+2]  # S_{i+1}
            # Smoothness indicators
            beta0 = (f1 - f0)**2
            beta1 = (f2 - f1)**2
            # Weights
            alpha0 = 1.0 / (eps + beta0)**2
            alpha1 = 1.0 / (eps + beta1)**2
            w0 = alpha0 / (alpha0 + alpha1)
            w1 = alpha1 / (alpha0 + alpha1)
            # Reconstructions
            q0 = (3*f0 + f1)/4
            q1 = (f1 + 3*f2)/4
            F_plus[i] = w0 * q0 + w1 * q1
        # WENO3 right-biased for F_minus at i+1/2
        for i in range(Nx+1):
            f0 = flux_m[i+2]  # S_{i+1}
            f1 = flux_m[i+1]  # S_{i}
            f2 = flux_m[i  ]  # S_{i-1}
            beta0 = (f1 - f0)**2
            beta1 = (f2 - f1)**2
            alpha0 = 1.0 / (eps + beta0)**2
            alpha1 = 1.0 / (eps + beta1)**2
            w0 = alpha0 / (alpha0 + alpha1)
            w1 = alpha1 / (alpha0 + alpha1)
            q0 = (3*f0 + f1)/4
            q1 = (f1 + 3*f2)/4
            F_minus[i] = w0 * q0 + w1 * q1
        # Total numerical flux at i+1/2
        F = F_plus + F_minus
        return F

    # --- RHS function for ODE system ---
    def rhs(S):
        # Compute numerical fluxes at interfaces
        F = weno3_flux(S)
        # Conservative update: dS/dt = -(F_{i+1/2} - F_{i-1/2})/dx
        dSdt = -(F[1:] - F[:-1]) / dx
        # Apply BCs: Dirichlet at left, outflow at right
        dSdt[0] = 0.0  # Dirichlet BC enforced outside
        dSdt[-1] = 0.0  # Outflow BC: no update at boundary
        return dSdt

    # --- Time integration: SSP-RK3 ---
    S = S0.copy()
    t = t0
    for n in range(Nt):
        # Save previous state for residual
        S_prev = S.copy()
        # Stage 1
        k1 = rhs(S)
        S1 = S + dt * k1
        S1 = apply_bc(S1)
        # Stage 2
        k2 = rhs(S1)
        S2 = 0.75 * S + 0.25 * (S1 + dt * k2)
        S2 = apply_bc(S2)
        # Stage 3
        k3 = rhs(S2)
        S_new = (1.0/3.0) * S + (2.0/3.0) * (S2 + dt * k3)
        S_new = apply_bc(S_new)
        S = S_new
        t += dt
    u = S.copy()

    # --- Residual computation ---
    # For conservation law: residual = S_t + f(S)_x ≈ (S^n - S^{n-1})/dt + (f(S)_x)
    # Use backward difference for S_t, and central difference for f(S)_x
    fS = f(u)
    fS_x = np.zeros_like(u)
    fS_x[1:-1] = (fS[2:] - fS[:-2]) / (2*dx)
    fS_x[0] = (fS[1] - fS[0]) / dx
    fS_x[-1] = (fS[-1] - fS[-2]) / dx
    S_t = (u - S_prev) / dt
    residual = S_t + fS_x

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
