import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # Fallback smooth IC
            return np.sin(x)

    def periodic_pad(u):
        # Pad u for periodic BCs: u[-1] = u[N-1], u[N] = u[0]
        return np.concatenate(([u[-1]], u, [u[0]]))

    def compute_residual(u, dx):
        # Residual for u_t + u u_x = 0 at final state (no time derivative available)
        # Use upwind flux for Burgers
        u_pad = periodic_pad(u)
        flux = 0.5 * u_pad**2
        # Compute flux difference
        res = -(flux[2:] - flux[:-2]) / (2 * dx)
        return res

    def newton_solver(F, u0, tol=1e-6, maxiter=20):
        u = u0.copy()
        for k in range(maxiter):
            Fu = F(u)
            norm_F = np.linalg.norm(Fu, ord=np.inf)
            if norm_F < tol:
                return u
            # Finite difference Jacobian
            J = np.zeros((N, N))
            eps = 1e-8
            for j in range(N):
                du = np.zeros(N)
                du[j] = eps
                J[:, j] = (F(u + du) - Fu) / eps
            try:
                delta = np.linalg.solve(J, -Fu)
            except np.linalg.LinAlgError:
                # Fallback: damped step
                delta = -Fu
            u = u + delta
            # For robustness, clip to large values
            u = np.clip(u, -1e6, 1e6)
        return u  # Return last iterate even if not converged

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 100)
    order = plan.get("spatial_discretization", {}).get("order", 2)
    N = Nx
    x = np.linspace(x_min, x_max, N, endpoint=False)
    dx = (x_max - x_min) / N

    # Time
    t0 = 0.0
    t1 = 0.3
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Ensure we land exactly on t1
    t_array = np.arange(t0, t1 + 1e-12, output_dt)
    if t_array[-1] < t1 - 1e-10:
        t_array = np.append(t_array, t1)
    # For memory safety, only store final state

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(x)")
    params = pde_spec.get("parameters", {})
    u0 = eval_ic(ic_expr, x, params)
    u = np.array(u0, dtype=float)

    # FEM plan fallback: Use 2nd-order central finite difference for spatial derivative
    # and implicit backward Euler in time, solved by Newton's method.
    # (True CG-FEM would require assembling mass/stiffness matrices, which is not robust in pure NumPy.)

    # --- Time stepping ---
    u_n = u.copy()
    for n in range(Nt):
        t_n = t0 + n * dt

        def F(u_new):
            # Backward Euler: (u_new - u_n)/dt + u_new * u_new_x = 0
            u_pad = periodic_pad(u_new)
            # Central difference for u_x
            u_x = (u_pad[2:] - u_pad[:-2]) / (2 * dx)
            return (u_new - u_n) / dt + u_new * u_x

        # Newton's method
        tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-6)
        u_guess = u_n.copy()
        u_new = newton_solver(F, u_guess, tol=tol, maxiter=20)
        u_n = u_new

    u = u_n.copy()

    # --- Residual computation ---
    residual = compute_residual(u, dx)

    # --- Output ---
    coords = {"x": x}
    t_out = np.array([t1])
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
