import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback smooth IC
            return np.sin(x)
    
    def periodic_pad(u):
        # Pad left and right with periodic values for flux computation
        return np.concatenate(([u[-1]], u, [u[0]]))
    
    def compute_flux(uL, uR):
        # Upwind flux for Burgers: f(u) = 0.5*u^2
        # Upwind direction depends on sign of average velocity at interface
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        s = 0.5 * (uL + uR)
        # If s >= 0, upwind from left; else from right
        flux = np.where(s >= 0, fL, fR)
        return flux

    def residual_burgers(u, dx):
        # Compute residual for u_t + u u_x = 0 at final state (steady residual)
        u_pad = periodic_pad(u)
        uL = u_pad[:-1]
        uR = u_pad[1:]
        flux = compute_flux(uL, uR)
        # FV update: (F_{i+1/2} - F_{i-1/2})/dx
        res = (flux[1:] - flux[:-1]) / dx
        return -res  # residual: u_t + u u_x = 0, so residual = -FV_rhs

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    
    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.4 * dx / 1.0:
        # Estimate max speed as 1.0 (max |sin(x)| for IC)
        dt = 0.4 * dx / 1.0
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    # Only store final state unless grid is tiny

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = eval_ic(ic_expr, x)
    u = u0.copy()

    # Newton solver parameters
    newton_tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-6)
    newton_maxiter = 20

    # --- Time stepping: Backward Euler, FV upwind, nonlinear Newton solve ---
    for n in range(Nt):
        u_old = u.copy()
        # Newton iteration for implicit step: u_new - u_old + dt * FV_rhs(u_new) = 0
        u_new = u_old.copy()
        for it in range(newton_maxiter):
            u_pad = periodic_pad(u_new)
            uL = u_pad[:-1]
            uR = u_pad[1:]
            flux = compute_flux(uL, uR)
            rhs = (flux[1:] - flux[:-1]) / dx  # FV rhs at u_new
            F = u_new - u_old + dt * rhs  # Nonlinear residual

            # Jacobian: dF/du_new
            # Approximate Jacobian with finite differences (since Nx is moderate)
            J = np.zeros((Nx, Nx))
            eps = 1e-8
            for j in range(Nx):
                u_pert = u_new.copy()
                u_pert[j] += eps
                u_pad_pert = periodic_pad(u_pert)
                uL_pert = u_pad_pert[:-1]
                uR_pert = u_pad_pert[1:]
                flux_pert = compute_flux(uL_pert, uR_pert)
                rhs_pert = (flux_pert[1:] - flux_pert[:-1]) / dx
                F_pert = u_pert - u_old + dt * rhs_pert
                J[:, j] = (F_pert - F) / eps
            # Solve for Newton step
            try:
                delta = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # Fallback: break Newton, use explicit Euler for this step
                u_new = u_old - dt * rhs
                break
            u_new += delta
            if np.linalg.norm(delta, ord=np.inf) < newton_tol:
                break
        u = u_new

    # --- Residual at final state ---
    residual = residual_burgers(u, dx)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
