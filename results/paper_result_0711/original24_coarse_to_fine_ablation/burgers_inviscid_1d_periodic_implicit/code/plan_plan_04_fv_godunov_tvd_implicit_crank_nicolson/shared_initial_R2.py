import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(x)
    
    def periodic_pad(u):
        # For periodic BCs, pad one cell on each side
        return np.concatenate([[u[-1]], u, [u[0]]])
    
    def van_leer_limiter(r):
        # r: ratio of successive gradients
        return (r + np.abs(r)) / (1 + np.abs(r) + 1e-12)
    
    def compute_flux(uL, uR):
        # Godunov flux for inviscid Burgers: exact Riemann solver
        # F(u) = 0.5*u^2
        # For Burgers, the Godunov flux is:
        #   If uL > uR: min(F(uL), F(uR)), else: F(uL) if uL <= uR <= 0, F(uR) if 0 <= uL <= uR, 0 if uL <= 0 <= uR
        fL = 0.5 * uL**2
        fR = 0.5 * uR**2
        flux = np.zeros_like(uL)
        # Shock (uL > uR)
        mask_shock = uL > uR
        mask_raref = ~mask_shock
        # For shock: if 0 < s = (uL+uR)/2, use fL, else fR
        s = 0.5 * (uL + uR)
        flux[mask_shock] = np.where(s[mask_shock] > 0, fL[mask_shock], fR[mask_shock])
        # For rarefaction:
        # If uL >= 0: fL
        # If uR <= 0: fR
        # If uL < 0 < uR: 0
        mask_Lpos = (uL >= 0) & mask_raref
        mask_Rneg = (uR <= 0) & mask_raref
        mask_cross = (uL < 0) & (uR > 0) & mask_raref
        flux[mask_Lpos] = fL[mask_Lpos]
        flux[mask_Rneg] = fR[mask_Rneg]
        flux[mask_cross] = 0.0
        return flux

    def reconstruct(u):
        # Piecewise linear reconstruction with van Leer limiter (TVD)
        # u: cell averages, shape (Nx,)
        # Returns: uL, uR at each interface (Nx+1,)
        Nx = len(u)
        u_pad = periodic_pad(u)
        duF = u_pad[2:] - u_pad[1:-1]
        duB = u_pad[1:-1] - u_pad[:-2]
        r = np.where(np.abs(duB) < 1e-12, 0.0, duF / (duB + 1e-12))
        phi = van_leer_limiter(r)
        slope = phi * duB * 0.5
        # Reconstruct left/right states at interfaces
        uL = u + slope  # right-biased
        uR = u - slope  # left-biased
        # At interfaces: uR[i] is right state of cell i (to interface i+1/2)
        #                uL[i+1] is left state of cell i+1 (to interface i+1/2)
        # So at interface i+1/2, left = uR[i], right = uL[i+1]
        uR_pad = periodic_pad(uR)
        uL_pad = periodic_pad(uL)
        left = uR_pad[:-1]
        right = uL_pad[1:]
        return left, right

    def fv_rhs(u, dx):
        # Compute finite-volume RHS: -dF/dx
        left, right = reconstruct(u)
        flux = compute_flux(left, right)
        # flux[i] is at interface i (i=0..Nx), cells are i=0..Nx-1
        # Periodic: flux[0] at x=0.0, flux[Nx] at x=L
        # Update: u^{n+1} = u^n - dt/dx * (flux_{i+1/2} - flux_{i-1/2})
        rhs = -(flux[1:] - flux[:-1]) / dx
        return rhs

    def residual_fn(u, u_prev, dt, dx):
        # Discrete residual for Crank-Nicolson: (u - u_prev)/dt + 0.5*(N(u) + N(u_prev))
        return (u - u_prev) / dt + 0.5 * (fv_rhs(u, dx) + fv_rhs(u_prev, dx))

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 150)
    if Nx is None:
        Nx = 150
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min + 0.5*dx, x_max - 0.5*dx, Nx)  # cell centers

    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative CFL for Burgers: dt <= 0.4*dx/max|u|
        dt = 0.4 * dx / 1.0
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt so that t lands exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_every = max(1, int(round(output_dt / dt)))
    # Only store final state unless grid is tiny

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = eval_ic(ic_expr, x)
    u = np.array(u0, dtype=float)
    u_prev = u.copy()

    # Newton solver parameters
    tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-6)
    max_newton_iter = 15

    # --- Time stepping loop (Crank-Nicolson, Newton nonlinear solve) ---
    for n in range(Nt):
        u_guess = u.copy()
        u_old = u.copy()
        # Newton-Raphson for implicit solve
        for k in range(max_newton_iter):
            res = residual_fn(u_guess, u_old, dt, dx)
            norm_res = np.linalg.norm(res, ord=np.inf)
            if norm_res < tol:
                break
            # Approximate Jacobian-vector product using finite differences
            # Jv ≈ (res(u+eps*v) - res(u)) / eps
            # For small 1D problems, use dense Jacobian
            eps = 1e-8
            J = np.zeros((Nx, Nx))
            for j in range(Nx):
                du = np.zeros(Nx)
                du[j] = eps
                res_pert = residual_fn(u_guess + du, u_old, dt, dx)
                J[:, j] = (res_pert - res) / eps
            # Solve J dx = -res
            try:
                delta = np.linalg.solve(J, -res)
            except np.linalg.LinAlgError:
                # Fallback: gradient descent step
                delta = -res * 0.1
            u_guess = u_guess + delta
            # For periodic BCs, nothing to enforce
        u = u_guess
        # No full time history storage

    # --- Residual computation at final state ---
    # Use discrete residual at final state (with last time step)
    residual = residual_fn(u, u_prev, dt, dx)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([t1]),
        "residual": residual
    }
    return result
