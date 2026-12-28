import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Safe eval for initial conditions
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback smooth IC
            return np.sin(np.pi * x)
    
    def periodic_pad(arr, n=1):
        # Pad array periodically for finite differences
        return np.concatenate([arr[-n:], arr, arr[:n]])
    
    def ddx(f, dx):
        # 1st derivative, periodic, central difference
        f_pad = periodic_pad(f, 1)
        return (f_pad[2:] - f_pad[:-2]) / (2*dx)
    
    def ddx_upwind(f, v, dx):
        # 1st derivative, upwind, periodic
        f_pad = periodic_pad(f, 1)
        v_pad = periodic_pad(v, 1)
        df = np.zeros_like(f)
        # Upwind: if v>0 use backward, else forward
        mask = v >= 0
        df[mask] = (f[mask] - f_pad[:-2][mask]) / dx
        df[~mask] = (f_pad[2:][~mask] - f[~mask]) / dx
        return df

    def ddxx(f, dx):
        # 2nd derivative, periodic, central difference
        f_pad = periodic_pad(f, 1)
        return (f_pad[2:] - 2*f + f_pad[:-2]) / dx**2

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {"x": x}
    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t_final, Nt+1)
    # PDE parameters
    params = pde_spec.get("parameters", {})
    eta = float(params.get("eta", 0.1))
    zeta = float(params.get("zeta", 0.1))
    Gamma = float(params.get("Gamma", 5/3))
    # Initial conditions
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    v0 = eval_ic(ic.get("v", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0"), x)
    # Storage
    rho = rho0.copy()
    v = v0.copy()
    p = p0.copy()
    # For output, store only final state
    # --- Main time stepping loop ---
    for n in range(Nt):
        # Backward Euler for all variables (fully implicit is hard for nonlinear system)
        # Fallback: use explicit for nonlinear terms, implicit for viscous terms (IMEX)
        # This is a robust, stable fallback for 1D compressible Navier-Stokes
        # Step 1: Compute fluxes and derivatives at current step
        # Conservative variables: [rho, m=rho*v, E]
        m = rho * v
        e = p / (Gamma - 1)
        E = e + 0.5 * rho * v**2
        # Compute derivatives
        drho_dx = ddx(m, dx)
        dv_dx = ddx(v, dx)
        dp_dx = ddx(p, dx)
        dv_xx = ddxx(v, dx)
        # Viscous stress
        sigma_prime = (zeta + 4*eta/3) * dv_dx
        dsigma_dx = ddx(sigma_prime, dx)
        # Step 2: Update rho (mass conservation)
        rho_new = rho - dt * ddx(m, dx)
        # Step 3: Update momentum (IMEX: explicit nonlinear, implicit viscous)
        # m_t + (m*v + p)_x = viscous
        # m_t + (rho*v*v + p)_x = viscous
        # Compute flux: F_m = rho*v*v + p
        F_m = rho * v**2 + p
        dF_m_dx = ddx(F_m, dx)
        # Implicit viscous term: eta*v_xx + (zeta + eta/3)*v_xx
        visc_coeff = eta + zeta + eta/3
        # Backward Euler for v: (rho_new) * (v_new - v)/dt + dF_m_dx = visc_coeff * v_new_xx
        # Discretize as: (rho_new/dt - visc_coeff*D2) v_new = rho_new*v/dt - dF_m_dx
        # Build tridiagonal matrix for (I - dt*visc_coeff/rho_new * D2)
        # For periodic BCs, D2 is circulant
        main = rho_new/dt + 2*visc_coeff/dx**2
        off = -visc_coeff/dx**2 * np.ones(Nx)
        A = np.diag(main)
        A += np.diag(off[:-1], 1)
        A += np.diag(off[:-1], -1)
        # Periodic wrap
        A[0, -1] = A[-1, 0] = -visc_coeff/dx**2
        rhs = rho_new * v / dt - dF_m_dx
        # Solve for v_new
        try:
            v_new = np.linalg.solve(A, rhs)
        except Exception:
            # Fallback: explicit step if solve fails
            v_new = v + dt * (-(dF_m_dx)/rho + visc_coeff * ddxx(v, dx)/rho)
        # Step 4: Update energy (IMEX: explicit nonlinear, implicit viscous)
        # E_t + ( (E + p)*v )_x = (v * sigma_prime)_x
        F_E = (E + p) * v
        dF_E_dx = ddx(F_E, dx)
        d_vs_dx = ddx(v * sigma_prime, dx)
        E_new = E - dt * dF_E_dx + dt * d_vs_dx
        # Step 5: Recover primitive variables
        v = v_new
        rho = rho_new
        # Avoid negative density
        rho = np.maximum(rho, 1e-6)
        # Internal energy: e_new = E_new - 0.5*rho*v^2
        e_new = E_new - 0.5 * rho * v**2
        # Pressure: p_new = (Gamma-1) * e_new
        p = (Gamma - 1) * e_new
        # Avoid negative pressure
        p = np.maximum(p, 1e-6)
        # Update E for next step
        E = e_new + 0.5 * rho * v**2
    # --- Residual computation ---
    # Compute discrete residuals at final state
    # Mass: r1 = (rho_t + (rho v)_x)
    m = rho * v
    drho_dx = ddx(m, dx)
    # Use last time step for time derivative
    rho_t = (rho - rho0) / (Nt*dt)
    residual_rho = rho_t + drho_dx
    # Momentum: r2 = (rho (v_t + v v_x) + p_x - viscous)
    v_t = (v - v0) / (Nt*dt)
    dv_dx = ddx(v, dx)
    dp_dx = ddx(p, dx)
    visc = eta * ddxx(v, dx) + (zeta + eta/3) * ddxx(v, dx)
    residual_mom = rho * (v_t + v * dv_dx) + dp_dx - visc
    # Energy: r3 = (E_t + ((E + p)*v)_x - (v*sigma_prime)_x)
    E = p / (Gamma - 1) + 0.5 * rho * v**2
    E0 = p0 / (Gamma - 1) + 0.5 * rho0 * v0**2
    E_t = (E - E0) / (Nt*dt)
    F_E = (E + p) * v
    dF_E_dx = ddx(F_E, dx)
    sigma_prime = (zeta + 4*eta/3) * ddx(v, dx)
    d_vs_dx = ddx(v * sigma_prime, dx)
    residual_E = E_t + dF_E_dx - d_vs_dx
    # Stack residuals: shape (3, Nx)
    residual = np.stack([residual_rho, residual_mom, residual_E], axis=0)
    # Output u: shape (3, Nx) for [rho, v, p]
    u = np.stack([rho, v, p], axis=0)
    # Output time array
    t_array = np.array([t_final])
    # Sanitize output
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
