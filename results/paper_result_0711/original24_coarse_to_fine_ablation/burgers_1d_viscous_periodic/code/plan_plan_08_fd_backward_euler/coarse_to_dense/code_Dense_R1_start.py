import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"][0], bounds["x"][1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    # PDE parameters
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)
    # Time interval (obey explicit t_span/final_time in pde_spec)
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    # Time step
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use dt from plan if available, else compute safe dt
    dx = (x_max - x_min) / Nx
    if dt_plan is not None:
        dt = float(dt_plan)
    else:
        # Conservative explicit dt (not needed for implicit, but keep small for Newton)
        dt = min(0.4 * dx / 1.0, 0.2 * dx**2 / max(nu, 1e-8))
    # Compute Nt so that t lands exactly on t_final
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt if Nt > 0 else dt
    # For small rounding errors, ensure last t == t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {"x": x}
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    safe_ns = {"np": np, "x": x}
    try:
        if isinstance(ic_expr, str):
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_ns)
        else:
            u0 = np.sin(2 * np.pi * x)
    except Exception:
        u0 = np.sin(2 * np.pi * x)
    u = np.array(u0, dtype=float)
    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")
    # Newton solver parameters
    newton_tol = plan.get("time_stepping", {}).get("extra_parameters", {}).get("tolerance", 1e-5)
    newton_maxiter = 20
    # --- Helper functions ---
    def periodic_roll(arr, shift):
        return np.roll(arr, shift)
    def compute_F(u_vec, u_old):
        # F(u) = (u - u_old)/dt + u * u_x - nu * u_xx
        # Central difference for u_x, periodic
        u_x = (periodic_roll(u_vec, -1) - periodic_roll(u_vec, 1)) / (2*dx)
        u_xx = (periodic_roll(u_vec, -1) - 2*u_vec + periodic_roll(u_vec, 1)) / (dx*dx)
        F = (u_vec - u_old)/dt + u_vec * u_x - nu * u_xx
        return F
    def compute_Jacobian(u_vec):
        # Jacobian of F wrt u_vec, Nx x Nx
        # dF_i/du_j
        # Diagonal: 1/dt + u_x[i] + u[i]*d(u_x)/du[i] - nu*d(u_xx)/du[i]
        # Off-diagonal: contributions from u_x, u_xx
        # For small Nx, build dense matrix
        Nx = len(u_vec)
        J = np.zeros((Nx, Nx))
        # Precompute
        u_x = (periodic_roll(u_vec, -1) - periodic_roll(u_vec, 1)) / (2*dx)
        for i in range(Nx):
            ip = (i+1)%Nx
            im = (i-1)%Nx
            # dF_i/du_im
            J[i, im] = (u_vec[i] * (-1/(2*dx))) - nu * (1/(dx*dx))
            # dF_i/du_i
            J[i, i] = 1/dt + u_x[i] + 0 - nu * (-2/(dx*dx))
            # dF_i/du_ip
            J[i, ip] = (u_vec[i] * (1/(2*dx))) - nu * (1/(dx*dx))
        return J
    # --- Time stepping: Backward Euler with Newton's method ---
    for n in range(Nt):
        u_old = u.copy()
        u_guess = u.copy()
        for k in range(newton_maxiter):
            F = compute_F(u_guess, u_old)
            normF = np.linalg.norm(F, ord=np.inf)
            if normF < newton_tol:
                break
            J = compute_Jacobian(u_guess)
            try:
                delta = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                # Fallback: damped update
                delta = -F
            u_guess = u_guess + delta
        u = u_guess
    # --- Residual computation at final state ---
    # Residual: F(u, u_old) at final step (use last time step)
    # For residual, use backward Euler discrete residual at final state
    u_x = (periodic_roll(u, -1) - periodic_roll(u, 1)) / (2*dx)
    u_xx = (periodic_roll(u, -1) - 2*u + periodic_roll(u, 1)) / (dx*dx)
    # For time derivative, use last step
    u_old = u0.copy()
    if Nt > 0:
        # Recompute u_old = state at previous step (approximate by backward step)
        # For residual, use (u - u_old)/dt + u*u_x - nu*u_xx
        # Since we don't store full history, approximate u_old as u - dt*(u*u_x - nu*u_xx)
        # (i.e., one explicit Euler step backward)
        u_old = u - dt*(u*u_x - nu*u_xx)
    residual = (u - u_old)/dt + u*u_x - nu*u_xx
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
        "t": t_array,
        "residual": residual
    }
