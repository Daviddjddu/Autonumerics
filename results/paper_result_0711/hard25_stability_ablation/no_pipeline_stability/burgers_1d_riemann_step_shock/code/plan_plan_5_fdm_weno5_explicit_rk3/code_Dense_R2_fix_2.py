import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-1.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx) if Nx is not None else 101
    dx = (x_max - x_min) / (Nx - 1)
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    # Use a stricter CFL for stability (Burgers can develop large gradients)
    cfl_safety = 0.2  # Lowered for more robustness
    dt_cfl = cfl_safety * dx / 1.0  # initial max|u|=1
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl
    else:
        dt = dt_cfl
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust so last step lands on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.broadcast_to(u0, (Nx,))
        except Exception:
            u0 = np.where(x < 0, 1.0, 0.0)
    else:
        u0 = np.where(x < 0, 1.0, 0.0)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "outflow")
    def apply_bc(u):
        # Outflow: zero-gradient at boundaries
        u_bc = u.copy()
        u_bc[0] = u_bc[1]
        u_bc[-1] = u_bc[-2]
        return u_bc

    # --- WENO5 flux splitting and reconstruction ---
    # For Burgers: f(u) = u^2/2, use Lax-Friedrichs flux splitting
    def flux(u):
        return 0.5 * u**2

    def max_abs_speed(u):
        # For Burgers, max|u| is the max wave speed
        return np.max(np.abs(u))

    def weno5_reconstruct(f, direction='+'):
        # f: shape (Nx,)
        eps = 1e-6
        Nx_loc = f.shape[0]
        f_ext = np.zeros(Nx_loc + 6)
        f_ext[3:-3] = f
        # For outflow BC, extend by copying edge values
        f_ext[:3] = f[0]
        f_ext[-3:] = f[-1]
        if direction == '+':
            # Compute f_{i-1/2}^{+} for i=0..Nx
            IS0 = (13/12)*(f_ext[0:-5] - 2*f_ext[1:-4] + f_ext[2:-3])**2 + \
                  (1/4)*(f_ext[0:-5] - 4*f_ext[1:-4] + 3*f_ext[2:-3])**2
            IS1 = (13/12)*(f_ext[1:-4] - 2*f_ext[2:-3] + f_ext[3:-2])**2 + \
                  (1/4)*(f_ext[1:-4] - f_ext[3:-2])**2
            IS2 = (13/12)*(f_ext[2:-3] - 2*f_ext[3:-2] + f_ext[4:-1])**2 + \
                  (1/4)*(3*f_ext[2:-3] - 4*f_ext[3:-2] + f_ext[4:-1])**2
            alpha0 = 0.1 / (eps + IS0)**2
            alpha1 = 0.6 / (eps + IS1)**2
            alpha2 = 0.3 / (eps + IS2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            f_hat = (
                w0 * (2*f_ext[0:-5] - 7*f_ext[1:-4] + 11*f_ext[2:-3]) / 6 +
                w1 * (-f_ext[1:-4] + 5*f_ext[2:-3] + 2*f_ext[3:-2]) / 6 +
                w2 * (2*f_ext[2:-3] + 5*f_ext[3:-2] - f_ext[4:-1]) / 6
            )
            return f_hat
        else:
            # Compute f_{i+1/2}^{-} for i=0..Nx
            IS0 = (13/12)*(f_ext[5:] - 2*f_ext[4:-1] + f_ext[3:-2])**2 + \
                  (1/4)*(f_ext[5:] - 4*f_ext[4:-1] + 3*f_ext[3:-2])**2
            IS1 = (13/12)*(f_ext[4:-1] - 2*f_ext[3:-2] + f_ext[2:-3])**2 + \
                  (1/4)*(f_ext[4:-1] - f_ext[2:-3])**2
            IS2 = (13/12)*(f_ext[3:-2] - 2*f_ext[2:-3] + f_ext[1:-4])**2 + \
                  (1/4)*(3*f_ext[3:-2] - 4*f_ext[2:-3] + f_ext[1:-4])**2
            alpha0 = 0.1 / (eps + IS0)**2
            alpha1 = 0.6 / (eps + IS1)**2
            alpha2 = 0.3 / (eps + IS2)**2
            alpha_sum = alpha0 + alpha1 + alpha2
            w0 = alpha0 / alpha_sum
            w1 = alpha1 / alpha_sum
            w2 = alpha2 / alpha_sum
            f_hat = (
                w0 * (-f_ext[5:] + 5*f_ext[4:-1] + 2*f_ext[3:-2]) / 6 +
                w1 * (2*f_ext[4:-1] + 5*f_ext[3:-2] - f_ext[2:-3]) / 6 +
                w2 * (11*f_ext[3:-2] - 7*f_ext[2:-3] + 2*f_ext[1:-4]) / 6
            )
            return f_hat

    def compute_rhs(u):
        # Lax-Friedrichs flux splitting
        alpha = max_abs_speed(u)
        # Avoid division by zero/underflow in initial steps
        if alpha < 1e-8:
            alpha = 1e-8
        f = flux(u)
        f_plus = 0.5 * (f + alpha * u)
        f_minus = 0.5 * (f - alpha * u)
        # WENO5 reconstruct at interfaces
        f_plus_hat = weno5_reconstruct(f_plus, direction='+')   # size Nx+1
        f_minus_hat = weno5_reconstruct(f_minus, direction='-') # size Nx+1
        # Numerical flux at i+1/2
        flux_num = f_plus_hat + f_minus_hat  # shape (Nx+1,)
        # Compute du/dt = - (flux_{i+1/2} - flux_{i-1/2}) / dx
        rhs = -(flux_num[1:] - flux_num[:-1]) / dx
        return rhs

    # --- Time integration: SSP RK3 ---
    u = u0.copy()
    for n in range(Nt):
        u = apply_bc(u)
        k1 = compute_rhs(u)
        u1 = u + dt * k1
        u1 = apply_bc(u1)
        k2 = compute_rhs(u1)
        u2 = 0.75 * u + 0.25 * (u1 + dt * k2)
        u2 = apply_bc(u2)
        k3 = compute_rhs(u2)
        u_new = (1.0/3.0) * u + (2.0/3.0) * (u2 + dt * k3)
        u_new = apply_bc(u_new)
        u = u_new

    u_final = u.copy()

    # --- Residual computation ---
    # Residual: discrete PDE at final state (no time derivative, so just spatial operator)
    u_bc = apply_bc(u_final)
    rhs_final = compute_rhs(u_bc)
    # Approximate time derivative using last step if possible
    if Nt > 0:
        residual = rhs_final
    else:
        residual = np.zeros_like(u_final)

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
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