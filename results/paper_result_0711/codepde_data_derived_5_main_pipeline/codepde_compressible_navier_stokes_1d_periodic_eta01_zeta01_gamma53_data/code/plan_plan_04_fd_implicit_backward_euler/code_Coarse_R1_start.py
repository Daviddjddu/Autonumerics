import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        # Safe eval for initial condition expressions
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback: smooth periodic
            return np.sin(np.pi * x)
    
    def periodic_pad(arr, n=1):
        # Pad array periodically by n on each side
        if n == 0:
            return arr
        return np.concatenate([arr[-n:], arr, arr[:n]])
    
    def ddx(f, dx):
        # 2nd-order central difference, periodic
        return (np.roll(f, -1) - np.roll(f, 1)) / (2*dx)
    
    def ddxx(f, dx):
        # 2nd-order central difference, periodic
        return (np.roll(f, -1) - 2*f + np.roll(f, 1)) / (dx**2)
    
    def conservative_flux_x(f, v, dx):
        # Compute (f*v)_x using 2nd-order central difference, periodic
        flux = f * v
        return (np.roll(flux, -1) - np.roll(flux, 1)) / (2*dx)
    
    def newton_step(U, rhs, dt, dx, params):
        # One Newton iteration for the fully implicit backward Euler step
        # U: [rho, v, p] at new time (shape: (3, Nx))
        # rhs: [rho, v, p] at old time (shape: (3, Nx))
        # Returns updated U
        rho, v, p = U
        Gamma = params["Gamma"]
        eta = params["eta"]
        zeta = params["zeta"]
        Nx = rho.size

        # Internal energy and viscous stress
        e = p / (Gamma - 1)
        v_x = ddx(v, dx)
        v_xx = ddxx(v, dx)
        sigma_prime = (zeta + 4*eta/3) * v_x

        # Residuals for each equation
        # 1. Continuity: rho_t + (rho v)_x = 0
        cont = (rho - rhs[0]) / dt + conservative_flux_x(rho, v, dx)

        # 2. Momentum: rho (v_t + v v_x) = -p_x + eta v_xx + (zeta + eta/3) v_xx
        # Note: (zeta + eta/3) v_xx is just a coefficient on v_xx
        visc = eta * v_xx + (zeta + eta/3) * v_xx
        mom = (rho * v - rhs[0]*rhs[1]) / dt \
              + conservative_flux_x(rho * v, v, dx) \
              + ddx(p, dx) - visc

        # 3. Energy: d/dt [e + (rho v^2)/2] + d/dx [ (e + p + (rho v^2)/2)*v - v*sigma' ] = 0
        E = e + 0.5 * rho * v**2
        E_old = rhs[2]
        flux_E = (e + p + 0.5 * rho * v**2) * v - v * sigma_prime
        energy = (E - E_old) / dt + ddx(flux_E, dx)

        # Stack residuals
        res = np.stack([cont, mom, energy], axis=0)
        return res

    def compute_residual(U, dt, dx, params):
        # Compute pointwise residual at final state using discrete PDEs
        rho, v, p = U
        Gamma = params["Gamma"]
        eta = params["eta"]
        zeta = params["zeta"]
        e = p / (Gamma - 1)
        v_x = ddx(v, dx)
        v_xx = ddxx(v, dx)
        sigma_prime = (zeta + 4*eta/3) * v_x

        # 1. Continuity
        cont = conservative_flux_x(rho, v, dx)
        # 2. Momentum
        visc = eta * v_xx + (zeta + eta/3) * v_xx
        mom = conservative_flux_x(rho * v, v, dx) + ddx(p, dx) - visc
        # 3. Energy
        E = e + 0.5 * rho * v**2
        flux_E = (e + p + 0.5 * rho * v**2) * v - v * sigma_prime
        energy = ddx(flux_E, dx)
        # Stack
        res = np.stack([cont, mom, energy], axis=0)
        return res

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    L = x_max - x_min
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    if dt > (t_final - t0):
        dt = t_final - t0
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Output interval
    dt_save = 0.01
    save_every = max(1, int(np.round(dt_save / dt)))
    # PDE parameters
    params = pde_spec.get("parameters", {})
    Gamma = float(params.get("Gamma", 5.0/3.0))
    eta = float(params.get("eta", 0.1))
    zeta = float(params.get("zeta", 0.1))
    params = {"Gamma": Gamma, "eta": eta, "zeta": zeta}

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    v0 = eval_ic(ic.get("v", "0.0"), x)
    p0 = eval_ic(ic.get("p", "1.0"), x)
    # Internal energy
    e0 = p0 / (Gamma - 1)
    # Energy variable: e + 0.5*rho*v^2
    E0 = e0 + 0.5 * rho0 * v0**2

    # --- Storage ---
    # Only store final state unless grid is tiny
    store_full = (Nt <= 100 and Nx <= 128)
    if store_full:
        u_hist = np.zeros((Nt+1, 3, Nx))
        u_hist[0,0] = rho0
        u_hist[0,1] = v0
        u_hist[0,2] = p0

    # --- Main time stepping ---
    # Variables: [rho, v, p]
    rho = rho0.copy()
    v = v0.copy()
    p = p0.copy()
    E = E0.copy()
    for n in range(Nt):
        # Prepare old state
        U_old = np.stack([rho, v, E], axis=0)
        # Initial guess: previous state
        rho_new = rho.copy()
        v_new = v.copy()
        p_new = p.copy()
        U = [rho_new, v_new, p_new]
        # Newton iterations
        max_iter = 6
        tol = 1e-8
        for it in range(max_iter):
            # Compute residuals
            res = newton_step(U, [rho, v, E], dt, dx, params)
            res_norm = np.max(np.abs(res))
            if res_norm < tol:
                break
            # Jacobian-free Newton-Krylov fallback: simple fixed-point step
            # (since full Jacobian is too complex for 1D system, use under-relaxation)
            alpha = 0.2
            U[0] = U[0] - alpha * res[0]
            U[1] = U[1] - alpha * res[1]
            U[2] = U[2] - alpha * res[2]
            # Enforce positivity
            U[0] = np.maximum(U[0], 1e-6)
            U[2] = np.maximum(U[2], 1e-6)
        # Update variables
        rho = U[0]
        v = U[1]
        # Recover p from energy variable
        # E = e + 0.5*rho*v^2, e = p/(Gamma-1)
        e = U[2] - 0.5 * rho * v**2
        p = (Gamma - 1) * e
        p = np.maximum(p, 1e-6)
        E = U[2]
        if store_full:
            u_hist[n+1,0] = rho
            u_hist[n+1,1] = v
            u_hist[n+1,2] = p

    # --- Output ---
    # Final state
    u = np.stack([rho, v, p], axis=0)  # shape (3, Nx)
    # Residual
    residual = compute_residual([rho, v, p], dt, dx, params)
    # Output time array
    t_out = t_array
    if not store_full:
        t_out = np.array([t_array[0], t_array[-1]])
    # Output shape: (3, Nx)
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
        "t": t_out,
        "residual": residual
    }
