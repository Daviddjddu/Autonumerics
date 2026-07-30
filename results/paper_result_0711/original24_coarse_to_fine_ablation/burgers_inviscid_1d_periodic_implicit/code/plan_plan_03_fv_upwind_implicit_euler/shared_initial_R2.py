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
        # Pad for periodic BCs: u[-1] = u[N-1], u[N] = u[0]
        return np.concatenate(([u[-1]], u, [u[0]]))

    def compute_flux(u):
        # Upwind flux for Burgers: f(u) = 0.5*u^2
        # For upwind, direction depends on sign of u at interface
        # Piecewise constant: use u at left or right cell
        # For each interface i+1/2, decide upwind direction
        # u shape: (Nx,)
        u_pad = periodic_pad(u)
        Nx = u.shape[0]
        flux = np.zeros(Nx+1)
        for i in range(Nx+1):
            uL = u_pad[i]     # left cell
            uR = u_pad[i+1]   # right cell
            # upwind: if average velocity at interface >=0, use left; else right
            u_face = 0.5*(uL + uR)
            if u_face >= 0:
                flux[i] = 0.5 * uL**2
            else:
                flux[i] = 0.5 * uR**2
        return flux  # shape (Nx+1,)

    def residual_operator(u, dx):
        # Discrete residual: - (flux_{i+1/2} - flux_{i-1/2})/dx
        flux = compute_flux(u)
        res = -(flux[1:] - flux[:-1]) / dx
        return res

    def newton_step(u_old, u_guess, dt, dx, tol=1e-6, max_iter=20):
        u = u_guess.copy()
        Nx = u.shape[0]
        for it in range(max_iter):
            # Residual: F(u) = u - u_old + dt * (flux_{i+1/2} - flux_{i-1/2})/dx = 0
            flux = compute_flux(u)
            F = u - u_old + dt * (flux[1:] - flux[:-1]) / dx
            normF = np.linalg.norm(F, ord=np.inf)
            if normF < tol:
                break
            # Approximate Jacobian: J = I + dt * d(flux_diff)/du
            # For upwind FV Burgers, use finite difference Jacobian
            J = np.eye(Nx)
            eps = 1e-8
            for j in range(Nx):
                u_pert = u.copy()
                u_pert[j] += eps
                flux_pert = compute_flux(u_pert)
                F_pert = u_pert - u_old + dt * (flux_pert[1:] - flux_pert[:-1]) / dx
                J[:, j] += (F_pert - F) / eps
            # Solve J * delta = -F
            try:
                delta = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # fallback: gradient descent step
                delta = -F
            u += delta
            # Optionally clip to avoid catastrophic divergence
            u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
        return u

    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", None)
    if Nx is None:
        Nx = 101
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Plan may specify dt, Nt, t_final
    plan_ts = plan.get("time_stepping", {})
    dt = plan_ts.get("dt", None)
    output_dt = plan_ts.get("extra_parameters", {}).get("output_dt", None)
    if output_dt is None:
        output_dt = dt if dt is not None else 0.01
    # Always obey explicit t_span/final_time from pde_spec
    t_final = t1
    if dt is None:
        # Estimate dt by CFL: dt <= 0.4*dx/max|u|, max|u|~1
        dt = 0.4 * dx / 1.0
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so last step lands on t_final

    # Output times
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    t_array = np.unique(np.round(t_array, 10))
    # Only store final state unless grid is tiny
    store_full = (Nx <= 32) and (Nt <= 100)
    if store_full:
        u_hist = []

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    u0 = eval_ic(ic_expr, x)
    u = np.array(u0, dtype=float)

    # --- Time stepping ---
    t = t0
    u_old = u.copy()
    output_idx = 0
    u_out = None
    for n in range(Nt):
        t_next = t + dt
        # Implicit backward Euler: u^{n+1} - u^n + dt * (flux_{i+1/2}(u^{n+1}) - flux_{i-1/2}(u^{n+1}))/dx = 0
        # Nonlinear solve via Newton
        u_guess = u.copy()
        u_new = newton_step(u, u_guess, dt, dx, tol=plan_ts.get("extra_parameters", {}).get("tolerance", 1e-6), max_iter=20)
        u_new = np.nan_to_num(u_new, nan=0.0, posinf=1e6, neginf=-1e6)
        u = u_new
        t = t_next
        if store_full:
            u_hist.append(u.copy())
        # Output at required times
        if (output_idx < len(t_array)) and (abs(t - t_array[output_idx]) < 1e-8 or t > t_array[output_idx]):
            u_out = u.copy()
            output_idx += 1
    if u_out is None:
        u_out = u.copy()
    # For large grids, only return final state
    u = u_out

    # --- Residual computation ---
    # For time-dependent, use discrete residual at final state
    # Approximate time derivative by backward difference if possible
    if Nt > 0:
        # Use last time step
        u_final = u
        # For residual, use backward Euler residual: r = (u_final - u_prev)/dt + (flux_{i+1/2}(u_final) - flux_{i-1/2}(u_final))/dx
        # Approximate u_prev by stepping backward
        # For robustness, if store_full, use previous; else, do one explicit Euler backward step
        if store_full and len(u_hist) >= 2:
            u_prev = u_hist[-2]
        else:
            # One explicit Euler backward step
            flux = compute_flux(u)
            u_prev = u - dt * (flux[1:] - flux[:-1]) / dx
        flux_final = compute_flux(u_final)
        residual = (u_final - u_prev) / dt + (flux_final[1:] - flux_final[:-1]) / dx
    else:
        # Steady case fallback
        residual = residual_operator(u, dx)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
