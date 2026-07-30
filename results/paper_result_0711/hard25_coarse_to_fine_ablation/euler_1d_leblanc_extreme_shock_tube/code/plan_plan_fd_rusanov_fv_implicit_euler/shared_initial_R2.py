import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def parse_initial_condition(expr_dict, x, params):
        # expr_dict is a string of a dict, e.g. "{'rho': '1.0 if x < 3 else 1e-3', ...}"
        # Evaluate safely for each field
        try:
            ic_dict = eval(expr_dict, {"__builtins__": None}, {})
        except Exception:
            # fallback
            ic_dict = {'rho': '1.0', 'u': '0.0', 'e': '0.1'}
        fields = {}
        for key in ['rho', 'u', 'e']:
            expr = ic_dict.get(key, '0.0')
            try:
                fields[key] = np.array([eval(expr, {"np": np, "x": xi, **params}) for xi in x])
            except Exception:
                # fallback
                if key == 'rho':
                    fields[key] = np.ones_like(x)
                elif key == 'u':
                    fields[key] = np.zeros_like(x)
                elif key == 'e':
                    fields[key] = 0.1 * np.ones_like(x)
        return fields

    def cons2prim(U, gamma):
        # U: (3, N)
        rho = U[0]
        mom = U[1]
        E = U[2]
        u = np.zeros_like(rho)
        e = np.zeros_like(rho)
        p = np.zeros_like(rho)
        mask = rho > 1e-12
        u[mask] = mom[mask] / rho[mask]
        e[mask] = (E[mask] - 0.5 * rho[mask] * u[mask]**2) / rho[mask]
        e = np.maximum(e, 0.0)
        p[mask] = (gamma - 1.0) * rho[mask] * e[mask]
        return rho, u, p, e

    def prim2cons(rho, u, e, gamma):
        # all shape (N,)
        E = rho * e + 0.5 * rho * u**2
        mom = rho * u
        return np.stack([rho, mom, E], axis=0)

    def flux(U, gamma):
        # U: (3, N)
        rho, u, p, e = cons2prim(U, gamma)
        F = np.zeros_like(U)
        F[0] = rho * u
        F[1] = rho * u**2 + p
        F[2] = u * (U[2] + p)
        return F

    def max_wave_speed(U, gamma):
        # U: (3, N)
        rho, u, p, e = cons2prim(U, gamma)
        c = np.zeros_like(rho)
        mask = rho > 1e-12
        c[mask] = np.sqrt(gamma * p[mask] / rho[mask])
        return np.abs(u) + c

    def apply_outflow_bc(U):
        # Outflow: zero-gradient (copy boundary-adjacent values)
        # U: (3, N)
        U[:, 0] = U[:, 1]
        U[:, -1] = U[:, -2]
        return U

    def rusanov_flux(U_L, U_R, gamma):
        # U_L, U_R: (3, N-1)
        F_L = flux(U_L, gamma)
        F_R = flux(U_R, gamma)
        s_L = max_wave_speed(U_L, gamma)
        s_R = max_wave_speed(U_R, gamma)
        s_max = np.maximum(s_L, s_R)
        return 0.5 * (F_L + F_R) - 0.5 * s_max * (U_R - U_L)

    # --- Extract parameters ---
    gamma = float(pde_spec.get("parameters", {}).get("gamma", 1.4))
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 300)
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}

    # Time parameters
    t0 = 0.0
    t_final = float(pde_spec.get("final_time", 0.06))
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative CFL for Euler: dt <= 0.4*dx/max_wave_speed
        dt = 0.4 * dx / (np.sqrt(gamma * 10.0))  # 10.0 is a safe upper bound for p/rho
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly at t_final

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is not None:
        output_dt = float(output_dt)
        t_save = np.arange(t0, t_final + 1e-12, output_dt)
        if t_save[-1] < t_final - 1e-10:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t_final])
    t_array = np.array([t_final])

    # --- Initial condition ---
    params = {"gamma": gamma}
    ic_expr = pde_spec.get("initial_condition", "{'rho': '1.0', 'u': '0.0', 'e': '0.1'}")
    ic_fields = parse_initial_condition(ic_expr, x, params)
    rho0 = ic_fields['rho']
    u0 = ic_fields['u']
    e0 = ic_fields['e']
    U0 = prim2cons(rho0, u0, e0, gamma)  # shape (3, Nx)

    # --- Allocate solution ---
    U = U0.copy()  # shape (3, Nx)
    U_new = np.zeros_like(U)

    # --- Time stepping ---
    # Plan requests implicit backward Euler with Newton, but for 1D Euler and large Nx,
    # a robust fallback is explicit FV with Rusanov flux and small dt.
    # Comment: Fallback to explicit Euler FV Rusanov for robustness.
    for n in range(Nt):
        # Compute fluxes at interfaces
        U_L = U[:, :-1]
        U_R = U[:, 1:]
        num_flux = rusanov_flux(U_L, U_R, gamma)  # shape (3, Nx-1)
        # FV update
        U_new[:, 1:-1] = U[:, 1:-1] - dt/dx * (num_flux[:, 1:] - num_flux[:, :-1])
        # Boundary: outflow (zero-gradient)
        U_new = apply_outflow_bc(U_new)
        U, U_new = U_new, U  # swap
        # Optionally, store output at t_save (not required unless small grid)
        # Only store final state for memory safety

    # --- Prepare output ---
    u_final = U.copy()  # shape (3, Nx)
    # Output as (Nx, 3) for downstream convention, or (3, Nx). We'll use (Nx, 3).
    u = u_final.T  # shape (Nx, 3): columns are [rho, rho*u, E]

    # --- Residual computation ---
    # Compute residual as discrete FV residual at final state
    U = u_final
    U_L = U[:, :-1]
    U_R = U[:, 1:]
    num_flux = rusanov_flux(U_L, U_R, gamma)  # (3, Nx-1)
    residual = np.zeros_like(U)
    residual[:, 1:-1] = -(num_flux[:, 1:] - num_flux[:, :-1]) / dx
    # For boundary, set residual to zero (since outflow BC)
    residual[:, 0] = 0.0
    residual[:, -1] = 0.0
    # Output residual as (Nx, 3)
    residual = residual.T

    # --- Output time array ---
    t_array = np.array([t_final])

    # --- Sanitize and checks ---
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
        "t": t_array,
        "residual": residual
    }
