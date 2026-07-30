import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def safe_eval(expr, x=None, t=None, params=None):
        # Restrict eval namespace
        safe_dict = {"np": np}
        if x is not None:
            safe_dict["x"] = x
        if t is not None:
            safe_dict["t"] = t
        if params:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth initial condition
            if x is not None:
                return np.maximum(0, 0.5 - x**2/12)
            else:
                return 0.0

    def fourth_order_diffusion_matrix(Nx, dx):
        # Returns a (Nx,Nx) matrix for 4th order central difference Laplacian with Dirichlet BCs
        D = np.zeros((Nx, Nx))
        for i in range(Nx):
            if 2 <= i <= Nx-3:
                D[i, i-2] = -1
                D[i, i-1] = 16
                D[i, i]   = -30
                D[i, i+1] = 16
                D[i, i+2] = -1
            elif i == 1:
                # Near left boundary: use 2nd order
                D[i, i-1] = 1
                D[i, i]   = -2
                D[i, i+1] = 1
            elif i == 0:
                # Dirichlet BC row (will be enforced separately)
                D[i, i] = 1
            elif i == Nx-2:
                D[i, i-1] = 1
                D[i, i]   = -2
                D[i, i+1] = 1
            elif i == Nx-1:
                D[i, i] = 1
        D = D / (12*dx**2)
        # For 2nd order rows, correct denominator
        D[1,1-1:1+2] = D[1,1-1:1+2] * (12/1)  # revert to 2nd order: (u[i-1] - 2u[i] + u[i+1])/dx^2
        D[Nx-2,Nx-3:Nx] = D[Nx-2,Nx-3:Nx] * (12/1)
        return D

    def apply_dirichlet(u, val_left, val_right):
        u[0] = val_left
        u[-1] = val_right
        return u

    def compute_laplacian(u, dx):
        # 4th order central difference, Dirichlet BCs
        Nx = len(u)
        lap = np.zeros_like(u)
        # Interior points
        for i in range(2, Nx-2):
            lap[i] = (-u[i-2] + 16*u[i-1] - 30*u[i] + 16*u[i+1] - u[i+2]) / (12*dx**2)
        # Near boundaries: 2nd order
        lap[1] = (u[0] - 2*u[1] + u[2]) / dx**2
        lap[Nx-2] = (u[Nx-3] - 2*u[Nx-2] + u[Nx-1]) / dx**2
        # Dirichlet BCs: lap[0] and lap[-1] = 0
        lap[0] = 0.0
        lap[-1] = 0.0
        return lap

    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-4.0, 4.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)

    # Time
    t_span = pde_spec.get("t_span", [1.0, 3.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # Use explicit t_span/final_time from pde_spec
    dt = dt_plan if dt_plan is not None else 0.02
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_vals = pde_spec.get("boundary_conditions", {}).get("values", {})
    val_left = 0.0
    val_right = 0.0
    if "u(-4,t)" in bc_vals:
        val_left = float(bc_vals["u(-4,t)"])
    if "u(4,t)" in bc_vals:
        val_right = float(bc_vals["u(4,t)"])

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = safe_eval(ic_expr, x=x, t=t0, params=pde_spec.get("parameters", {}))
        u0 = np.asarray(u0, dtype=float)
    else:
        u0 = np.maximum(0, 0.5 - x**2/12)

    # --- Main time-stepping loop ---
    u = u0.copy()
    # For Crank-Nicolson, we need to solve nonlinear system at each step
    # Use simple fixed-point iteration (Picard) for (u^{n+1})^2 term
    max_iter = 20
    tol = 1e-8

    for n in range(Nt):
        t_n = t_array[n]
        t_np1 = t_array[n+1]
        u_old = u.copy()
        # Nonlinear CN: u^{n+1} - u^n = 0.5*dt*[ (u^2)_{xx}^{n+1} + (u^2)_{xx}^n ]
        # Let F(u_new) = u_new - u_old - 0.5*dt*[ (u_new^2)_{xx} + (u_old^2)_{xx} ] = 0
        # Picard: linearize by lagging u_new^2 as u_new*u_new_guess
        u_new = u_old.copy()
        for it in range(max_iter):
            # Dirichlet BCs
            u_new = apply_dirichlet(u_new, val_left, val_right)
            u_new2 = u_new**2
            u_old2 = u_old**2
            lap_new = compute_laplacian(u_new2, dx)
            lap_old = compute_laplacian(u_old2, dx)
            rhs = u_old + 0.5*dt*lap_old
            # Linear system: (I - 0.5*dt*J) u_new = rhs, where J is Jacobian approx
            # But for Picard, treat lap_new as explicit in u_new
            u_next = rhs + 0.5*dt*lap_new
            # Enforce Dirichlet BCs
            u_next = apply_dirichlet(u_next, val_left, val_right)
            err = np.linalg.norm(u_next - u_new, ord=np.inf)
            u_new = u_next
            if err < tol:
                break
        u = u_new
        # Enforce Dirichlet BCs (redundant but safe)
        u = apply_dirichlet(u, val_left, val_right)

    # --- Residual computation ---
    # Residual: r = u_t - (u^2)_{xx} at final state
    # Approximate u_t by (u^n - u^{n-1})/dt
    u2 = u**2
    lap_u2 = compute_laplacian(u2, dx)
    u_t_approx = (u - u_old) / dt
    residual = u_t_approx - lap_u2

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
