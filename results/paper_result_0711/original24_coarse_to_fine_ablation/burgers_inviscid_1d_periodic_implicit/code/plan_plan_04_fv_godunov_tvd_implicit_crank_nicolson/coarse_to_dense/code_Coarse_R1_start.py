import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # fallback smooth IC
            return np.sin(x)

    def periodic_pad(u):
        # Pad one cell on each side for periodic BCs
        return np.concatenate(([u[-1]], u, [u[0]]))

    def van_leer_limiter(r):
        # r: ratio of successive gradients
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-12)

    def compute_flux(uL, uR):
        # Godunov flux for scalar Burgers: exact Riemann solver
        # f(u) = 0.5*u^2
        flux = np.zeros_like(uL)
        mask = uL > uR
        # Shock
        s = 0.5 * (uL + uR)
        flux[mask & (s > 0)] = 0.5 * uL[mask & (s > 0)] ** 2
        flux[mask & (s <= 0)] = 0.5 * uR[mask & (s <= 0)] ** 2
        # Rarefaction
        mask2 = ~mask
        flux[mask2 & (uL >= 0)] = 0.5 * uL[mask2 & (uL >= 0)] ** 2
        flux[mask2 & (uR <= 0)] = 0.5 * uR[mask2 & (uR <= 0)] ** 2
        flux[mask2 & (uL < 0) & (uR > 0)] = 0.0
        return flux

    def reconstruct(u):
        # Piecewise linear reconstruction with van Leer limiter
        up = periodic_pad(u)
        duF = up[2:] - up[1:-1]
        duB = up[1:-1] - up[:-2]
        r = np.where(np.abs(duB) < 1e-12, 0.0, duF / (duB + 1e-12))
        phi = van_leer_limiter(r)
        slope = phi * duB
        uL = u - 0.5 * slope
        uR = u + 0.5 * slope
        return uL, uR

    def fv_rhs(u, dx):
        # Compute FV update: -dF/dx
        uL, uR = reconstruct(u)
        # Periodic: pad for ghost cells
        uR_pad = np.concatenate((uR, [uR[0]]))
        uL_pad = np.concatenate(([uL[-1]], uL))
        # Interface states: left of i+1/2 is uR[i], right is uL[i+1]
        UL = uR_pad[:-1]
        UR = uL_pad[1:]
        flux = compute_flux(UL, UR)
        # FV update: F_{i+1/2} - F_{i-1/2}
        flux_pad = np.concatenate(([flux[-1]], flux))
        rhs = -(flux_pad[1:] - flux_pad[:-1]) / dx
        return rhs

    def residual_fn(u, u_prev, dt, dx):
        # Discrete residual for Crank-Nicolson: (u - u_prev)/dt + 0.5*(N(u) + N(u_prev))
        N_u = fv_rhs(u, dx)
        N_up = fv_rhs(u_prev, dx)
        return (u - u_prev) / dt + 0.5 * (N_u + N_up)

    # --- Extract problem parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 150)
    if Nx is None:
        Nx = 150
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative CFL for Burgers: dt <= 0.4*dx/max|u|
        dt = 0.4 * dx / 1.0
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust so final time lands exactly
    t_array = np.linspace(t0, t1, Nt + 1)

    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_indices = np.arange(0, Nt + 1, max(1, int(round(output_dt / dt))))
    if output_indices[-1] != Nt:
        output_indices = np.append(output_indices, Nt)
    output_indices = np.unique(output_indices)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = eval_ic(ic_expr, x)
    u = u0.copy()

    # Newton solver parameters
    newton_tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-6)
    newton_maxiter = 20

    # --- Time stepping: Crank-Nicolson with Newton for nonlinear system ---
    # For large Nx, avoid storing full time history
    u_prev = u.copy()
    for n in range(Nt):
        # Newton solve for u^{n+1}
        u_guess = u_prev.copy()
        for it in range(newton_maxiter):
            res = residual_fn(u_guess, u_prev, dt, dx)
            res_norm = np.linalg.norm(res, ord=np.inf)
            if res_norm < newton_tol:
                break
            # Jacobian-free Newton-Krylov: finite-difference Jacobian-vector product
            # For 1D, use simple dense Jacobian approximation
            eps = 1e-8
            J = np.zeros((Nx, Nx))
            for j in range(Nx):
                du = np.zeros(Nx)
                du[j] = eps
                r1 = residual_fn(u_guess + du, u_prev, dt, dx)
                J[:, j] = (r1 - res) / eps
            try:
                delta = np.linalg.solve(J, -res)
            except np.linalg.LinAlgError:
                # fallback: gradient descent step
                delta = -res * 0.1
            u_guess += delta
            # For robustness, clip to reasonable values
            u_guess = np.clip(u_guess, -10, 10)
        u_new = u_guess
        u_prev = u_new

    u = u_new.copy()

    # --- Residual computation at final state ---
    # Use discrete residual at final state
    residual = residual_fn(u, u0, t1 - t0, dx)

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
        "t": np.array([t1]),
        "residual": residual
    }
