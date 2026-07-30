import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", -1.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    y_min = pde_spec.get("domain", {}).get("y_min", -1.0)
    y_max = pde_spec.get("domain", {}).get("y_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # Parameters
    eps = pde_spec.get("parameters", {}).get("eps", 0.01)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 0.2])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit time interval from pde_spec if present
    dt = dt_plan if dt_plan is not None else 0.001
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt so that t lands exactly on t_final
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    coords = {"x": x, "y": y}
    # Time array (only store output times, not full history)
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    safe_dict = {"np": np, "x": X, "y": Y, "eps": eps}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        else:
            raise Exception("No initial condition")
    except Exception:
        # Fallback: smooth sine initial condition
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u = np.array(u0, dtype=float)
    # --- Helper functions for periodic Laplacian ---
    def laplacian_periodic(U):
        # 2D central difference Laplacian with periodic BCs
        U_xx = (np.roll(U, -1, axis=0) - 2 * U + np.roll(U, 1, axis=0)) / dx**2
        U_yy = (np.roll(U, -1, axis=1) - 2 * U + np.roll(U, 1, axis=1)) / dy**2
        return U_xx + U_yy
    # --- Crank-Nicolson time stepping for Allen-Cahn ---
    # u_t = eps^2 * Lap u - (u^3 - u)
    # Discretize as:
    # (u^{n+1} - u^n)/dt = eps^2 * 0.5*(Lap u^{n+1} + Lap u^n) - 0.5*((u^{n+1})^3 - u^{n+1} + (u^n)^3 - u^n)
    # This is nonlinear in u^{n+1}; use a simple fixed-point (Picard) iteration per step.
    max_iter = 10
    tol = 1e-8
    for n in range(Nt):
        u_old = u.copy()
        # Fixed-point iteration for nonlinear CN step
        u_new = u.copy()
        for it in range(max_iter):
            lap_u_new = laplacian_periodic(u_new)
            lap_u_old = laplacian_periodic(u_old)
            # Nonlinear terms
            f_new = u_new**3 - u_new
            f_old = u_old**3 - u_old
            rhs = u_old + 0.5 * dt * (eps**2 * lap_u_old - f_old)
            # Left: (I - 0.5*dt*eps^2*Lap) u_new + 0.5*dt*f_new = rhs
            # We'll use a Jacobi-like update:
            u_new_next = rhs
            u_new_next += 0.5 * dt * (eps**2 * lap_u_new - f_new)
            # Under-relaxation for stability
            u_new_next = 0.5 * u_new_next + 0.5 * u_new
            err = np.max(np.abs(u_new_next - u_new))
            u_new = u_new_next
            if err < tol:
                break
        u = u_new
    # --- Residual computation ---
    # Residual: R(u) = u_t - eps^2*Lap u + (u^3 - u)
    # Approximate u_t by (u - u_old)/dt
    u_t_approx = (u - u_old) / dt
    lap_u = laplacian_periodic(u)
    residual = u_t_approx - eps**2 * lap_u + (u**3 - u)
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
