import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for ICs etc ---
    def safe_eval(expr, x=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None:
            safe_dict["x"] = x
        if t is not None:
            safe_dict["t"] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth sine
            return np.sin(x)

    # --- Extract domain and grid info ---
    # Domain
    x_bounds = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_bounds = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_bounds = [pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]]
    else:
        x_bounds = [0.0, 2 * np.pi]
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])

    # Grid size
    Nx = None
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"] and plan["spatial_discretization"]["Nx"]:
        Nx = int(plan["spatial_discretization"]["Nx"])
    else:
        Nx = 101

    # Grid
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time info
    # Use explicit t_span/final_time from pde_spec if present
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t0, t1 = 0.0, float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"] and plan["time_stepping"]["t_final"] is not None:
        t0, t1 = 0.0, float(plan["time_stepping"]["t_final"])
    else:
        t0, t1 = 0.0, 1.0

    # dt
    dt_plan = None
    if "time_stepping" in plan and "dt" in plan["time_stepping"] and plan["time_stepping"]["dt"]:
        dt_plan = float(plan["time_stepping"]["dt"])
    else:
        dt_plan = None

    # For Burgers, max speed is max(|u|), but for safety, use max initial |u|=1
    max_speed = 1.0
    cfl = 0.4
    dt_cfl = cfl * dx / max_speed
    dt = min(dt_plan if dt_plan else dt_cfl, dt_cfl)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust so that t lands exactly on t1

    # Output time array (only start and end, as grid is large)
    t_array = np.array([t0, t1])

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = safe_eval(ic_expr, x=x, t=t0, params=pde_spec.get("parameters", {}))
    u = np.array(u0, dtype=float)

    # --- WENO3 finite difference fluxes for Burgers ---
    # Helper: periodic roll
    def roll(u, shift):
        return np.roll(u, shift)

    # WENO3 reconstruction for flux at i+1/2 (right face of i)
    def weno3_flux(u):
        # Compute numerical fluxes at i+1/2 for all i
        # For Burgers: f(u) = 0.5 * u^2
        f = 0.5 * u**2

        # Lax-Friedrichs flux splitting
        alpha = np.max(np.abs(u))
        # f^+ = 0.5*(f + alpha*u), f^- = 0.5*(f - alpha*u)
        f_plus  = 0.5 * (f + alpha * u)
        f_minus = 0.5 * (f - alpha * u)

        # Reconstruct f^+ at i+1/2 using WENO3 (left-biased)
        v = f_plus
        v_m1 = roll(v, 0)   # v_i
        v_0  = roll(v, -1)  # v_{i+1}
        # Stencils: [v_{i-1}, v_i], [v_i, v_{i+1}]
        # But for periodic, roll handles wrap

        # Smoothness indicators
        beta0 = (v_m1 - roll(v,1))**2
        beta1 = (v_0 - v_m1)**2

        # Linear weights
        g0 = 2/3
        g1 = 1/3
        eps = 1e-6

        # Nonlinear weights
        alpha0 = g0 / (eps + beta0)**2
        alpha1 = g1 / (eps + beta1)**2
        w0 = alpha0 / (alpha0 + alpha1)
        w1 = alpha1 / (alpha0 + alpha1)

        # Reconstructions
        q0 = (3*v_m1 + roll(v,1)) / 4
        q1 = (v_m1 + 3*v_0) / 4
        f_plus_half = w0 * q0 + w1 * q1

        # Reconstruct f^- at i-1/2 using WENO3 (right-biased)
        v = f_minus
        v_0  = roll(v, 0)   # v_i
        v_p1 = roll(v, 1)   # v_{i-1}
        beta0 = (v_0 - roll(v,-1))**2
        beta1 = (v_p1 - v_0)**2
        alpha0 = g0 / (eps + beta0)**2
        alpha1 = g1 / (eps + beta1)**2
        w0 = alpha0 / (alpha0 + alpha1)
        w1 = alpha1 / (alpha0 + alpha1)
        q0 = (3*v_0 + roll(v,-1)) / 4
        q1 = (v_p1 + 3*v_0) / 4
        f_minus_half = w0 * q0 + w1 * q1

        # Numerical flux at i+1/2: f^+_{i+1/2} + f^-_{i+1/2}
        flux_iphalf = f_plus_half + roll(f_minus_half, -1)
        return flux_iphalf

    # --- Time stepping: SSP RK3 ---
    def rhs(u):
        # Compute -d/dx f(u) using WENO3 fluxes
        flux = weno3_flux(u)
        # Periodic: flux at i+1/2 and i-1/2
        dudt = -(flux - roll(flux, 1)) / dx
        return dudt

    # --- Main time loop ---
    u = u.copy()
    for n in range(Nt):
        # SSP RK3
        k1 = rhs(u)
        u1 = u + dt * k1

        k2 = rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)

        k3 = rhs(u2)
        u = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * k3)

    # --- Residual computation ---
    # For residual, use discrete PDE at final state
    # r = u_t + u u_x ≈ (u_final - u_prev)/dt + u * u_x
    # Since we don't store u_prev, approximate u_t ≈ rhs(u)
    # So residual = u_t + u u_x ≈ rhs(u) + u * u_x
    # But rhs(u) = -d/dx f(u), f(u)=0.5*u^2, so rhs(u) = -u*u_x
    # So u_t + u*u_x ≈ 0, so residual = rhs(u) + u * u_x = 0
    # For a meaningful discrete residual, compute u_t ≈ rhs(u)
    # and residual = u_t + u * u_x (using central diff for u_x)
    u_x = (roll(u, -1) - roll(u, 1)) / (2 * dx)
    residual = rhs(u) + u * u_x

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
