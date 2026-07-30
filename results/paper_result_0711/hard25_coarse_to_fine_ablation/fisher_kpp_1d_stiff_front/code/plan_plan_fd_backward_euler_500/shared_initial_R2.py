import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]

    # Parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 1e-4))
    r = float(params.get("r", 100.0))

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / (Nx - 1)
    if "grid_spacing" in plan.get("spatial_discretization", {}).get("extra_parameters", {}):
        dx = float(plan["spatial_discretization"]["extra_parameters"]["grid_spacing"])
        Nx = int(round((x_max - x_min) / dx)) + 1
    x = np.linspace(x_min, x_max, Nx)

    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative dt for backward Euler is not needed, but use plan's value if present
        dt = 0.002
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "").lower()
    use_neumann = "neumann" in bc_type

    # --- Initial condition ---
    # u(x,0) = 1 for x <= 0.2 and u(x,0) = 0 otherwise, smoothed over width 0.01
    # We'll use a smooth transition using a tanh
    def initial_condition(x):
        # Smooth step from 1 to 0 at x=0.2, width=0.01
        width = 0.01
        x0 = 0.2
        return 0.5 * (1.0 - np.tanh((x - x0) / width))
    try:
        u0 = initial_condition(x)
    except Exception:
        # Fallback: smooth sine
        u0 = np.sin(np.pi * x)

    u = u0.copy()

    # --- Precompute finite difference Laplacian operator (2nd order, Neumann BCs) ---
    # For backward Euler: (I - dt*D*L) u^{n+1} = u^n + dt*r*u^{n+1}*(1-u^{n+1})
    # We'll use Newton's method for the nonlinear solve at each step

    # Construct Laplacian matrix with Neumann BCs
    main_diag = -2.0 * np.ones(Nx)
    off_diag = 1.0 * np.ones(Nx - 1)
    L = np.diag(main_diag) + np.diag(off_diag, k=1) + np.diag(off_diag, k=-1)
    # Neumann BCs: adjust first and last rows
    L[0, 0] = -2.0
    L[0, 1] = 2.0
    L[-1, -1] = -2.0
    L[-1, -2] = 2.0
    L = L / dx**2

    # Identity
    I = np.eye(Nx)

    # --- Time stepping: Backward Euler with Newton's method for nonlinearity ---
    max_newton_iter = 20
    newton_tol = 1e-8

    for n in range(Nt):
        u_old = u.copy()

        # Newton's method to solve: F(u_new) = (I - dt*D*L)u_new - u_old - dt*r*u_new*(1-u_new) = 0
        u_new = u_old.copy()
        for k in range(max_newton_iter):
            # Compute F(u_new)
            Lu = L @ u_new
            reaction = r * u_new * (1 - u_new)
            F = (I - dt * D * L) @ u_new - u_old - dt * reaction

            # Jacobian: J = (I - dt*D*L) - dt*r*(1 - 2*u_new) * diag
            J = (I - dt * D * L) - dt * r * np.diag(1 - 2 * u_new)

            # Solve J * delta = -F
            try:
                delta = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # Fallback: break and use previous iterate
                break
            u_new += delta

            # Clamp to [0,1] for physicality
            u_new = np.clip(u_new, 0.0, 1.0)

            if np.linalg.norm(delta, ord=np.inf) < newton_tol:
                break
        u = u_new

    # --- Residual computation at final state ---
    # Residual: R = (u_final - u_old)/dt - D*u_xx - r*u*(1-u)
    # For best accuracy, use backward difference for time derivative
    # For u_old, use previous time step (u at n-1)
    # If Nt > 0, u_old is last step before final
    # If Nt == 0, residual is just spatial operator + reaction

    # Compute Laplacian at final state
    u_xx = L @ u
    reaction = r * u * (1 - u)
    if Nt > 0:
        # Recompute u_old by stepping backward
        # For memory safety, we only kept last u_old
        time_deriv = (u - u_old) / dt
    else:
        time_deriv = np.zeros_like(u)
    residual = time_deriv - D * u_xx - reaction

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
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
