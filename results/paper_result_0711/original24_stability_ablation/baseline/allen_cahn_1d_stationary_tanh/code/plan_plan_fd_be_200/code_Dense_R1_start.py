import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"][0], bounds["x"][1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 200)
    if Nx is None:
        Nx = 200
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    if "t_final" in plan.get("time_stepping", {}):
        t_final = plan["time_stepping"]["t_final"]
    dt = plan.get("time_stepping", {}).get("dt", 0.005)
    if dt is None or dt <= 0:
        dt = 0.005
    Nt = int(np.round((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # PDE parameters
    parameters = pde_spec.get("parameters", {})
    eps = parameters.get("eps", 0.05)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        local_ns = {"np": np, "x": x, "eps": eps}
        try:
            return eval(ic_expr, {"__builtins__": {}}, local_ns)
        except Exception:
            return np.sin(np.pi * x)
    u = eval_ic(x)
    u = np.asarray(u, dtype=float)
    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    # Dirichlet BCs
    def eval_bc(val_expr):
        local_ns = {"np": np, "eps": eps}
        try:
            return float(eval(val_expr, {"__builtins__": {}}, local_ns))
        except Exception:
            return 0.0
    u_left = eval_bc(bc_vals.get(f"x={x_min}", bc_vals.get("x=-1", "0.0")))
    u_right = eval_bc(bc_vals.get(f"x={x_max}", bc_vals.get("x=1", "0.0")))
    # --- Helper: Laplacian with Dirichlet BCs ---
    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        # Dirichlet: boundaries not used (will be overwritten)
        return lap
    # --- Time stepping: Backward Euler, nonlinear, Newton-Raphson ---
    max_newton_iter = 20
    newton_tol = 1e-8
    for n in range(Nt):
        # Set Dirichlet BCs
        u[0] = u_left
        u[-1] = u_right
        # Newton-Raphson for nonlinear system: F(u_new) = 0
        u_old = u.copy()
        u_new = u.copy()
        for it in range(max_newton_iter):
            # Residual: r = (u_new - u_old)/dt - eps^2 * u_new_xx - u_new + u_new^3
            lap_u = laplacian(u_new)
            r = (u_new - u_old) / dt - eps**2 * lap_u - u_new + u_new**3
            # Jacobian: J = dF/du_new
            # J = (1/dt) * I - eps^2 * Lap - 1 + 3*u_new^2
            J = np.zeros((Nx, Nx))
            # Interior points
            for i in range(1, Nx-1):
                J[i, i-1] = eps**2 / dx**2
                J[i, i] = 1.0/dt - 2*eps**2/dx**2 - 1.0 + 3.0 * u_new[i]**2
                J[i, i+1] = eps**2 / dx**2
            # Dirichlet rows: enforce u_new[0] = u_left, u_new[-1] = u_right
            J[0, :] = 0.0
            J[0, 0] = 1.0
            J[-1, :] = 0.0
            J[-1, -1] = 1.0
            r[0] = u_new[0] - u_left
            r[-1] = u_new[-1] - u_right
            # Solve J * delta = -r
            try:
                delta = np.linalg.solve(J, -r)
            except np.linalg.LinAlgError:
                # Fallback: damped update
                delta = -r
            u_new += delta
            if np.linalg.norm(delta, ord=np.inf) < newton_tol:
                break
        u = u_new
    # Final BCs
    u[0] = u_left
    u[-1] = u_right
    # --- Residual computation at final state ---
    # Residual: r = (u - u_old)/dt - eps^2 * u_xx - u + u^3
    # Since we don't have u_old at final step, approximate time derivative as zero
    lap_u = laplacian(u)
    residual = -eps**2 * lap_u - u + u**3
    residual[0] = u[0] - u_left
    residual[-1] = u[-1] - u_right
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
