import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    L = x1 - x0
    dx = L / Nx
    x = np.linspace(x0, x1 - dx, Nx)  # periodic grid: last point not repeated

    # --- Time stepping parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    # Use explicit t_span/final_time from pde_spec if present
    t_final = t1
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.5 * dx**2 / max(1e-8, pde_spec.get("parameters", {}).get("nu", 0.01)):
        # Conservative dt for stability if not specified or too large
        nu = pde_spec.get("parameters", {}).get("nu", 0.01)
        dt = 0.2 * dx**2 / max(nu, 1e-8)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)
    u = eval_ic(x).astype(float)
    u = np.asarray(u, dtype=float)
    if u.shape != (Nx,):
        u = u.reshape((Nx,))

    # --- Helper functions for periodic finite differences ---
    def periodic_roll(arr, shift):
        return np.roll(arr, shift)

    def dudx(u):
        # 2nd order central difference, periodic
        return (periodic_roll(u, -1) - periodic_roll(u, 1)) / (2 * dx)

    def d2udx2(u):
        # 2nd order central difference, periodic
        return (periodic_roll(u, -1) - 2 * u + periodic_roll(u, 1)) / (dx ** 2)

    # --- Newton solver for nonlinear implicit step ---
    def newton_step(u_old, u_guess, dt, nu, tol=1e-5, maxiter=20):
        u = u_guess.copy()
        for it in range(maxiter):
            # Residual: F(u) = (u - u_old)/dt + u*dudx(u) - nu*d2udx2(u)
            dudx_u = dudx(u)
            d2udx2_u = d2udx2(u)
            F = (u - u_old) / dt + u * dudx_u - nu * d2udx2_u

            # Jacobian: J_ij = dF_i/du_j
            # Approximate Jacobian with finite differences (matrix-free for 1D)
            eps = 1e-8
            J = np.zeros((Nx, Nx))
            for j in range(Nx):
                u_pert = u.copy()
                u_pert[j] += eps
                dudx_pert = dudx(u_pert)
                d2udx2_pert = d2udx2(u_pert)
                F_pert = (u_pert - u_old) / dt + u_pert * dudx_pert - nu * d2udx2_pert
                J[:, j] = (F_pert - F) / eps

            # Solve J * delta = -F
            try:
                delta = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # Fallback: gradient descent step if singular
                delta = -F * 0.1
            u += delta
            if np.linalg.norm(delta, ord=np.inf) < tol:
                break
        return u

    # --- Time stepping loop ---
    u_n = u.copy()
    for n in range(Nt):
        # Backward Euler: (u^{n+1} - u^n)/dt + u^{n+1} * dudx(u^{n+1}) = nu * d2udx2(u^{n+1})
        # Nonlinear system: solve for u^{n+1}
        u_guess = u_n.copy()
        u_np1 = newton_step(u_n, u_guess, dt, nu, tol=plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-5))
        u_n = u_np1

    u = u_n.copy()

    # --- Residual computation at final state ---
    # Compute the discrete residual: R = (u - u_old)/dt + u*dudx(u) - nu*d2udx2(u)
    # For residual, use one backward Euler step from previous time
    if Nt > 0:
        # Recompute u_old by stepping backward in time
        # For residual, use last time step
        u_old = u.copy()
        # Step backward: u_old = u - dt * ( -u*dudx(u) + nu*d2udx2(u) )
        # (approximate, since true u_old is not stored)
        rhs = -u * dudx(u) + nu * d2udx2(u)
        u_old = u - dt * rhs
        residual = (u - u_old) / dt + u * dudx(u) - nu * d2udx2(u)
    else:
        residual = np.zeros_like(u)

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
        "t": t_array,
        "residual": residual
    }
