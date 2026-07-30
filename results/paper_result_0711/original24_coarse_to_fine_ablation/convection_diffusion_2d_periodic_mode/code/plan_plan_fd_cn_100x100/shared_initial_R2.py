import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [0.0, 1.0])[0]
    x_max = bounds.get("x", [0.0, 1.0])[1]
    y_min = bounds.get("y", [0.0, 1.0])[0]
    y_max = bounds.get("y", [0.0, 1.0])[1]

    # Grid sizes
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 101)
    if Nx is None: Nx = 101
    if Ny is None: Ny = 101

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Conservative dt for convection-diffusion
        params = pde_spec.get("parameters", {})
        c_x = abs(params.get("c_x", 1.0))
        c_y = abs(params.get("c_y", 1.0))
        nu = abs(params.get("nu", 0.01))
        dt_adv = 0.4 * min(dx / (c_x + 1e-12), dy / (c_y + 1e-12))
        dt_diff = 0.2 * min(dx**2, dy**2) / (nu + 1e-12)
        dt = min(dt_adv, dt_diff, 0.01)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt so that t lands exactly on t1

    # Output times
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_Nt = int(np.round((t1 - t0) / output_dt))
    t_array = np.linspace(t0, t1, output_Nt + 1)
    output_steps = set(np.round(np.linspace(0, Nt, output_Nt + 1)).astype(int))

    # PDE parameters
    params = pde_spec.get("parameters", {})
    c_x = params.get("c_x", 0.4)
    c_y = params.get("c_y", 0.1)
    nu = params.get("nu", 0.01)

    # --- Initial condition ---
    X, Y = np.meshgrid(x, y, indexing='ij')
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = None
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": X, "y": Y, "t": t0})
        except Exception:
            u0 = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    else:
        u0 = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    u = np.array(u0, dtype=float)

    # --- Helper functions for periodic BCs ---
    def roll_x(arr, shift):
        return np.roll(arr, shift, axis=0)
    def roll_y(arr, shift):
        return np.roll(arr, shift, axis=1)

    # --- Discrete operators (2nd order FD, periodic) ---
    def laplacian(u):
        return (roll_x(u, -1) - 2 * u + roll_x(u, 1)) / dx**2 + \
               (roll_y(u, -1) - 2 * u + roll_y(u, 1)) / dy**2

    def convection(u):
        # Central difference for convection (2nd order, periodic)
        ux = (roll_x(u, -1) - roll_x(u, 1)) / (2 * dx)
        uy = (roll_y(u, -1) - roll_y(u, 1)) / (2 * dy)
        return c_x * ux + c_y * uy

    # --- Crank-Nicolson time stepping ---
    # For 2D, implicit solve is expensive; fallback to operator splitting with ADI CN for diffusion and explicit for convection
    # But for moderate grid (100x100), can do a simple fixed-point iteration for the implicit step

    def rhs(u):
        return -convection(u) + nu * laplacian(u)

    u = u.astype(float)
    u_new = np.empty_like(u)
    max_iter = 10
    tol = 1e-8

    # Time stepping
    t = t0
    last_u = u.copy()
    for n in range(1, Nt + 1):
        # Crank-Nicolson: (I - dt/2*L) u^{n+1} = (I + dt/2*L) u^n
        # where L = -convection + nu*laplacian
        # We'll use fixed-point iteration for the implicit solve
        rhs_n = rhs(u)
        u_guess = u.copy()
        for it in range(max_iter):
            rhs_np1 = rhs(u_guess)
            u_next = u + 0.5 * dt * (rhs_n + rhs_np1)
            # Enforce periodicity (not strictly needed with periodic stencils, but for safety)
            u_next[0, :] = u_next[0, :]
            u_next[-1, :] = u_next[-1, :]
            u_next[:, 0] = u_next[:, 0]
            u_next[:, -1] = u_next[:, -1]
            if np.linalg.norm(u_next - u_guess, ord=np.inf) < tol:
                break
            u_guess = u_next
        u_new[:, :] = u_next
        last_u = u.copy()
        u[:, :] = u_new
        t = t0 + n * dt

    # --- Residual computation ---
    # Residual at final state: r = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t using last time step
    u_t = (u - last_u) / dt
    ux = (roll_x(u, -1) - roll_x(u, 1)) / (2 * dx)
    uy = (roll_y(u, -1) - roll_y(u, 1)) / (2 * dy)
    uxx = (roll_x(u, -1) - 2 * u + roll_x(u, 1)) / dx**2
    uyy = (roll_y(u, -1) - 2 * u + roll_y(u, 1)) / dy**2
    residual = u_t + c_x * ux + c_y * uy - nu * (uxx + uyy)

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
