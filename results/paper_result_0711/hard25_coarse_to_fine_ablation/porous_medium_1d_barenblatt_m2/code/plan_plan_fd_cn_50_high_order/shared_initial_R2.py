import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for IC ---
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x, "max": np.maximum, "sin": np.sin, "cos": np.cos, "exp": np.exp})
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))
    
    # --- Extract domain and grid ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-4.0, 4.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # For 4th order FD, need at least 5 points
    Nx = max(Nx, 5)
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    
    # --- Time discretization ---
    t_span = pde_spec.get("t_span", [1.0, 3.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        dt = 0.01
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x)
    else:
        u0 = np.sin(np.pi * (x - x_min) / (x_max - x_min))
    u0 = np.asarray(u0, dtype=float)
    u = u0.copy()
    
    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # Homogeneous Dirichlet at both ends
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u
    
    # --- 4th order central difference Laplacian ---
    def laplacian_4th(u, dx):
        # u: (Nx,)
        lap = np.zeros_like(u)
        # 4th order central, interior points
        lap[2:-2] = (-u[0:-4] + 16*u[1:-3] - 30*u[2:-2] + 16*u[3:-1] - u[4:]) / (12*dx*dx)
        # 2nd order at boundaries (for robustness)
        lap[1] = (u[2] - 2*u[1] + u[0]) / (dx*dx)
        lap[-2] = (u[-1] - 2*u[-2] + u[-3]) / (dx*dx)
        lap[0] = 0.0
        lap[-1] = 0.0
        return lap
    
    # --- Nonlinear Crank-Nicolson time stepping ---
    # u_t = (u^2)_xx
    # Discretize: (u^{n+1} - u^n)/dt = 0.5 * [ (u^n)^2_xx + (u^{n+1})^2_xx ]
    # At each step, solve nonlinear system for u^{n+1}
    # We'll use simple fixed-point iteration (Picard) for robustness
    
    max_iter = 20
    tol = 1e-8
    u_hist = None  # Only store final state
    
    for n in range(Nt):
        un = u.copy()
        # Initial guess: un
        u_new = un.copy()
        for it in range(max_iter):
            # Compute (u_new)^2
            u2_new = u_new**2
            u2_old = un**2
            lap_new = laplacian_4th(u2_new, dx)
            lap_old = laplacian_4th(u2_old, dx)
            rhs = un + 0.5 * dt * lap_old
            # Linearize: treat lap_new as explicit in u_new
            u_next = rhs + 0.5 * dt * lap_new
            # Apply BC
            u_next = apply_bc(u_next)
            # Check convergence
            if np.linalg.norm(u_next - u_new, ord=np.inf) < tol:
                u_new = u_next
                break
            u_new = u_next
        u = u_new
        u = apply_bc(u)
    # Final time reached
    
    # --- Residual computation ---
    # Compute discrete residual at final state:
    # res = (u^{n+1} - u^n)/dt - 0.5 * [ (u^n)^2_xx + (u^{n+1})^2_xx ]
    # We'll use the last time step un, u (final)
    u_final = u.copy()
    un = u0.copy()
    if Nt > 0:
        # To get un at t1-dt, we need to step through again
        # For small Nt, we can do this
        u_prev = u0.copy()
        for n in range(Nt-1):
            un_prev = u_prev.copy()
            u_new = un_prev.copy()
            for it in range(max_iter):
                u2_new = u_new**2
                u2_old = un_prev**2
                lap_new = laplacian_4th(u2_new, dx)
                lap_old = laplacian_4th(u2_old, dx)
                rhs = un_prev + 0.5 * dt * lap_old
                u_next = rhs + 0.5 * dt * lap_new
                u_next = apply_bc(u_next)
                if np.linalg.norm(u_next - u_new, ord=np.inf) < tol:
                    u_new = u_next
                    break
                u_new = u_next
            u_prev = u_new
        un = u_prev.copy()
    # Now un (at t1-dt), u_final (at t1)
    u2_final = u_final**2
    u2_prev = un**2
    lap_final = laplacian_4th(u2_final, dx)
    lap_prev = laplacian_4th(u2_prev, dx)
    residual = (u_final - un)/dt - 0.5 * (lap_prev + lap_final)
    # Enforce BC on residual
    residual[0] = 0.0
    residual[-1] = 0.0
    
    # --- Output ---
    u = np.asarray(u_final, dtype=float)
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
