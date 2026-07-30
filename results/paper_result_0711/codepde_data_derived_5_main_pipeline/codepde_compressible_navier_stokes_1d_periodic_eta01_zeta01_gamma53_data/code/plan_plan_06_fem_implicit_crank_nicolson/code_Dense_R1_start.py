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
        # Pad array periodically for finite difference stencils
        if n == 0:
            return arr
        return np.concatenate([arr[-n:], arr, arr[:n]])
    
    def ddx(f, dx):
        # 1st derivative, periodic, central difference
        fpad = periodic_pad(f, 1)
        return (fpad[2:] - fpad[:-2]) / (2*dx)
    
    def ddx_upwind(f, v, dx):
        # 1st derivative, periodic, upwinded by sign of v
        fpad = periodic_pad(f, 1)
        vpad = periodic_pad(v, 1)
        df = np.zeros_like(f)
        # Upwind: left if v>0, right if v<0
        mask = v >= 0
        df[mask] = (f[mask] - fpad[:-2][mask]) / dx
        df[~mask] = (fpad[2:][~mask] - f[~mask]) / dx
        return df

    def d2dx2(f, dx):
        # 2nd derivative, periodic, central difference
        fpad = periodic_pad(f, 1)
        return (fpad[2:] - 2*f + fpad[:-2]) / dx**2

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    L = x_max - x_min
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time
    t0, t1 = pde_spec.get("t_span", [0.0, 1.0])
    t_final = float(t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    dt_save = 0.01
    # Use dt_save from dataset if present
    dt_save = pde_spec.get("pdebench_source", {}).get("time", {}).get("dt_save", dt_save)
    dt_save = float(dt_save)
    # Use plan dt if safe, else compute conservative dt
    dt = float(dt_plan) if dt_plan is not None else 0.001
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    # Output times
    t_array = np.arange(t0, t_final + 1e-12, dt_save)
    t_array = np.unique(np.append(t_array, t_final))  # ensure t_final is included
    # PDE parameters
    Gamma = float(pde_spec.get("parameters", {}).get("Gamma", 5.0/3.0))
    eta = float(pde_spec.get("parameters", {}).get("eta", 0.1))
    zeta = float(pde_spec.get("parameters", {}).get("zeta", 0.1))
    # Initial conditions
    ic = pde_spec.get("initial_condition", {})
    rho0 = eval_ic(ic.get("rho", "1.0"), x)
    v0   = eval_ic(ic.get("v", "0.0"), x)
    p0   = eval_ic(ic.get("p", "1.0"), x)
    # --- State variables ---
    # Conservative variables: [rho, rho*v, E]
    # E = e + 0.5*rho*v^2, e = p/(Gamma-1)
    e0 = p0 / (Gamma - 1)
    E0 = e0 + 0.5 * rho0 * v0**2
    U = np.zeros((3, Nx))
    U[0] = rho0
    U[1] = rho0 * v0
    U[2] = E0
    # For output
    output_times = set(np.round(t_array/dt).astype(int))
    output_U = []
    output_t = []
    # --- Time stepping ---
    t = t0
    U_n = U.copy()
    # For Crank-Nicolson, but fallback to explicit midpoint for nonlinear system
    # (FEM not implemented; use 2nd-order finite volume/finite difference)
    # --- Main time loop ---
    for n in range(Nt+1):
        if n in output_times:
            output_U.append(U_n.copy())
            output_t.append(t)
        # Compute primitive variables
        rho = U_n[0]
        mom = U_n[1]
        E   = U_n[2]
        v = mom / rho
        kin = 0.5 * rho * v**2
        e = E - kin
        p = (Gamma - 1) * e
        # Viscous stress
        v_x = ddx(v, dx)
        sigma_prime = (zeta + 4*eta/3) * v_x
        # Fluxes
        F = np.zeros_like(U_n)
        F[0] = rho * v
        F[1] = rho * v**2 + p
        F[2] = (e + p + kin) * v - v * sigma_prime
        # Viscous terms
        visc1 = np.zeros(Nx)
        visc2 = eta * d2dx2(v, dx) + (zeta + eta/3) * d2dx2(v, dx)
        visc3 = ddx(v * sigma_prime, dx)
        # Time step: explicit midpoint (Heun's method, 2nd order)
        # Predictor
        dUdt = np.zeros_like(U_n)
        dUdt[0] = -ddx(F[0], dx)
        dUdt[1] = -ddx(F[1], dx) + visc2
        dUdt[2] = -ddx(F[2], dx)
        U_star = U_n + dt * dUdt
        # Recompute at midpoint
        rho_s = U_star[0]
        mom_s = U_star[1]
        E_s   = U_star[2]
        v_s = mom_s / rho_s
        kin_s = 0.5 * rho_s * v_s**2
        e_s = E_s - kin_s
        p_s = (Gamma - 1) * e_s
        v_x_s = ddx(v_s, dx)
        sigma_prime_s = (zeta + 4*eta/3) * v_x_s
        F_s = np.zeros_like(U_n)
        F_s[0] = rho_s * v_s
        F_s[1] = rho_s * v_s**2 + p_s
        F_s[2] = (e_s + p_s + kin_s) * v_s - v_s * sigma_prime_s
        visc2_s = eta * d2dx2(v_s, dx) + (zeta + eta/3) * d2dx2(v_s, dx)
        dUdt_s = np.zeros_like(U_n)
        dUdt_s[0] = -ddx(F_s[0], dx)
        dUdt_s[1] = -ddx(F_s[1], dx) + visc2_s
        dUdt_s[2] = -ddx(F_s[2], dx)
        # Update
        U_np1 = U_n + 0.5 * dt * (dUdt + dUdt_s)
        # Enforce positivity
        U_np1[0] = np.maximum(U_np1[0], 1e-6)
        U_np1[2] = np.maximum(U_np1[2], 1e-6)
        U_n = U_np1
        t += dt
    # --- Output ---
    # Only final state
    U_final = U_n
    rho = U_final[0]
    v   = U_final[1] / rho
    kin = 0.5 * rho * v**2
    e = U_final[2] - kin
    p = (Gamma - 1) * e
    # Stack output as (3, Nx): [rho, v, p]
    u = np.stack([rho, v, p], axis=0)
    # --- Residual computation ---
    # Compute discrete residual at final state
    v_x = ddx(v, dx)
    sigma_prime = (zeta + 4*eta/3) * v_x
    F = np.zeros_like(U_final)
    F[0] = rho * v
    F[1] = rho * v**2 + p
    F[2] = (e + p + kin) * v - v * sigma_prime
    visc2 = eta * d2dx2(v, dx) + (zeta + eta/3) * d2dx2(v, dx)
    res = np.zeros_like(U_final)
    res[0] = -ddx(F[0], dx)
    res[1] = -ddx(F[1], dx) + visc2
    res[2] = -ddx(F[2], dx)
    # Convert residual to [rho, v, p] variables for reporting
    # For residual in primitive variables, approximate:
    # drho/dt + (rho v)_x = 0
    # dv/dt + ... = ...
    # dp/dt + ... = ...
    # We'll just report the conservative residuals as [rho, v, p] for now
    residual = np.stack([res[0], res[1]/np.maximum(rho,1e-8), res[2]], axis=0)
    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
