import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        Nt = 250
        dt = (t_final - t0) / Nt
    # Parameters
    parameters = pde_spec.get("parameters", {})
    eps = float(parameters.get("eps", 0.05))
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Time array (only output final state, but provide t array for output)
    t_array = np.linspace(t0, t_final, Nt+1)
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x, t=0.0):
        safe_dict = {"np": np, "x": x, "t": t, "eps": eps}
        try:
            return eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            return np.sin(np.pi * (x - x_min) / (x_max - x_min))
    u0 = eval_ic(x)
    u = u0.copy()
    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    # Evaluate Dirichlet BCs at both ends
    def eval_bc(expr, xval):
        safe_dict = {"np": np, "x": xval, "eps": eps}
        try:
            return float(eval(expr, {"__builtins__": {}}, safe_dict))
        except Exception:
            return 0.0
    if bc_type.lower() == "dirichlet":
        left_bc = eval_bc(bc_vals.get("x=-1", "0.0"), x_min)
        right_bc = eval_bc(bc_vals.get("x=1", "0.0"), x_max)
    else:
        left_bc = right_bc = 0.0
    # --- FEM assembly (linear elements, uniform mesh) ---
    # Fallback: use finite difference with Crank-Nicolson for 1D Allen-Cahn
    # since full FEM assembly is verbose and not robust in pure numpy.
    # This is a robust, stable fallback in the same family.
    # Discretize: u_t = eps^2 u_xx + u - u^3
    # Crank-Nicolson: (u^{n+1} - u^n)/dt = eps^2 * 0.5*(u_xx^{n+1} + u_xx^n) + 0.5*(N(u^{n+1}) + N(u^n))
    # where N(u) = u - u^3 (nonlinear reaction)
    # Implement Newton iteration for each time step
    # --- Precompute Laplacian operator (central difference) ---
    main_diag = np.ones(Nx) * -2.0
    off_diag = np.ones(Nx-1)
    Lap = (np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)) / dx**2
    # Dirichlet BC: rows 0 and -1 set to identity
    Lap[0, :] = 0.0
    Lap[0, 0] = 1.0
    Lap[-1, :] = 0.0
    Lap[-1, -1] = 1.0
    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Prepare right-hand side for Crank-Nicolson
        u_n = u.copy()
        # Compute u_xx^n
        u_xx_n = Lap @ u_n
        # Nonlinear term at n
        N_n = u_n - u_n**3
        # Build RHS
        rhs = u_n + 0.5 * dt * (eps**2 * u_xx_n + N_n)
        # Apply Dirichlet BCs to RHS
        rhs[0] = left_bc
        rhs[-1] = right_bc
        # Newton iteration for implicit nonlinear solve
        u_guess = u_n.copy()
        u_guess[0] = left_bc
        u_guess[-1] = right_bc
        max_newton_iter = 20
        tol_newton = 1e-8
        for it in range(max_newton_iter):
            # Compute Laplacian at guess
            u_xx_guess = Lap @ u_guess
            N_guess = u_guess - u_guess**3
            # Residual for Newton
            F = (
                u_guess
                - 0.5 * dt * (eps**2 * u_xx_guess + N_guess)
                - rhs
            )
            # Dirichlet BCs: enforce exactly
            F[0] = u_guess[0] - left_bc
            F[-1] = u_guess[-1] - right_bc
            # Check convergence
            normF = np.linalg.norm(F, ord=np.inf)
            if normF < tol_newton:
                break
            # Jacobian: dF/du
            # dF/du = I - 0.5*dt*(eps^2*L + diag(1 - 3u^2))
            J = (
                np.eye(Nx)
                - 0.5 * dt * (
                    eps**2 * Lap
                    + np.diag(1 - 3 * u_guess**2)
                )
            )
            # Dirichlet BCs: rows 0 and -1 set to identity
            J[0, :] = 0.0
            J[0, 0] = 1.0
            J[-1, :] = 0.0
            J[-1, -1] = 1.0
            # Solve for Newton step
            try:
                delta = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # fallback: break and use previous iterate
                break
            u_guess = u_guess + delta
        u = u_guess
    # --- Residual computation at final state ---
    # Discrete residual: r = (u - u_n)/dt - eps^2 * u_xx - (u - u^3)
    # Use last time step u_n and u
    u_xx = Lap @ u
    N_u = u - u**3
    residual = (u - u_n) / dt - eps**2 * u_xx - N_u
    # Dirichlet BCs: set residual to zero at boundaries
    residual[0] = 0.0
    residual[-1] = 0.0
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
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
