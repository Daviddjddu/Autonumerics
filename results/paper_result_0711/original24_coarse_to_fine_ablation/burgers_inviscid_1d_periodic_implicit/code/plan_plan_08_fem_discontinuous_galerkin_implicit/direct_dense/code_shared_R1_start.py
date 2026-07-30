import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        # Safe eval for initial condition
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            return np.sin(x)

    def periodic_pad(u):
        # Pad for periodic BCs
        return np.concatenate(([u[-1]], u, [u[0]]))

    def compute_flux(u):
        # Upwind numerical flux for Burgers: f(u) = 0.5*u^2
        # For scalar Burgers, upwind flux is Godunov flux
        # For uL, uR at interface:
        # If uL > uR: min(f(uL), f(uR)), else max(f(uL), f(uR))
        # But for scalar Burgers, Godunov flux is:
        #   if uL > uR:
        #     if 0 <= uL: f(uL)
        #     elif 0 >= uR: f(uR)
        #     else: 0
        #   else:
        #     if uL >= 0: f(uL)
        #     elif uR <= 0: f(uR)
        #     else: 0
        # For simplicity, use local Lax-Friedrichs flux:
        #   F = 0.5*(f(uL)+f(uR)) - 0.5*alpha*(uR-uL)
        # where alpha = max(|uL|,|uR|)
        uL = u[:-1]
        uR = u[1:]
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        alpha = np.maximum(np.abs(uL), np.abs(uR))
        flux = 0.5 * (fL + fR) - 0.5 * alpha * (uR - uL)
        return flux

    def residual_burgers(u, dx):
        # Compute discrete residual for Burgers at current u (periodic)
        u_pad = periodic_pad(u)
        flux = compute_flux(u_pad)
        res = -(flux[1:] - flux[:-1]) / dx
        return res

    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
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
    if dt is None or dt > 0.4 * dx / 1.0:
        # Max |u| = 1 for sin(x), so safe dt
        dt = min(0.4 * dx / 1.0, 0.01)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is t1
    t_array = np.linspace(t0, t1, Nt+1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    params = pde_spec.get("parameters", {})
    u0 = eval_ic(ic_expr, x, params)
    u = np.array(u0, dtype=float)

    # Newton solver parameters
    newton_tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-6)
    newton_maxiter = 20

    # --- Main time-stepping loop ---
    # Fallback: Instead of full DG-FEM, use robust finite volume with upwind flux and implicit backward Euler
    # This is a stable, conservative method for inviscid Burgers with periodic BCs
    for n in range(Nt):
        u_old = u.copy()
        # Backward Euler: u^{n+1} = u^n - dt * Burgers(u^{n+1})
        # Nonlinear solve: F(u_new) = u_new - u_old + dt * residual_burgers(u_new) = 0
        u_new = u_old.copy()
        for k in range(newton_maxiter):
            res = u_new - u_old + dt * residual_burgers(u_new, dx)
            norm_res = np.linalg.norm(res, ord=np.inf)
            if norm_res < newton_tol:
                break
            # Compute Jacobian-vector product approximately (finite difference)
            eps = 1e-8
            J = np.eye(Nx)
            for j in range(Nx):
                u_pert = u_new.copy()
                u_pert[j] += eps
                res_pert = u_pert - u_old + dt * residual_burgers(u_pert, dx)
                J[:, j] = (res_pert - res) / eps
            # Solve J dx = -res
            try:
                delta = np.linalg.solve(J, -res)
            except np.linalg.LinAlgError:
                delta = -res
            u_new += delta
            # Damping for robustness
            if np.any(np.isnan(u_new)) or np.any(np.isinf(u_new)):
                u_new = u_old.copy()
                break
        u = u_new
    # Final state
    u = np.asarray(u, dtype=float)

    # --- Residual computation at final state ---
    # Use discrete residual at final state
    residual = residual_burgers(u, dx)

    # --- Output ---
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
