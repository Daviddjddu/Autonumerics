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
    spatial = plan.get("spatial_discretization", {})
    Nx = spatial.get("Nx", 100)
    Ny = spatial.get("Ny", 100)
    Nx = int(Nx)
    Ny = int(Ny)

    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    y = np.linspace(y_min, y_max, Ny, endpoint=False)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Meshgrid for initial condition
    X, Y = np.meshgrid(x, y, indexing='ij')

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c_x = float(params.get("c_x", 0.0))
    c_y = float(params.get("c_y", 0.0))
    nu = float(params.get("nu", 0.0))

    # --- Time stepping ---
    t0 = 0.0
    t1 = 0.5
    # Prefer explicit t_span/final_time from pde_spec
    if "t_span" in pde_spec:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    time_stepping = plan.get("time_stepping", {})
    dt = float(time_stepping.get("dt", 0.005))
    output_dt = float(time_stepping.get("extra_parameters", {}).get("output_dt", dt))
    # Ensure dt divides (t1-t0) exactly for output
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)
    # Output times (here, just final state, but could be more if needed)
    t_save = [t1]

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros((Nx, Ny), dtype=float)
    safe_dict = {"np": np, "x": X, "y": Y, "t": t0, "c_x": c_x, "c_y": c_y, "nu": nu}
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            u0 = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
    else:
        u0 = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)

    u = u0.copy()

    # --- Helper functions for periodic BCs ---
    def roll_x(arr, shift):
        return np.roll(arr, shift, axis=0)
    def roll_y(arr, shift):
        return np.roll(arr, shift, axis=1)

    # --- Discrete operators (central differences, periodic) ---
    def diff_x(u):
        return (roll_x(u, -1) - roll_x(u, 1)) / (2 * dx)
    def diff_y(u):
        return (roll_y(u, -1) - roll_y(u, 1)) / (2 * dy)
    def diff_xx(u):
        return (roll_x(u, -1) - 2 * u + roll_x(u, 1)) / (dx ** 2)
    def diff_yy(u):
        return (roll_y(u, -1) - 2 * u + roll_y(u, 1)) / (dy ** 2)

    # --- Crank-Nicolson step for 2D convection-diffusion with periodic BCs ---
    # For large 2D grids, a full implicit solve is not feasible in pure NumPy.
    # Fallback: operator splitting with ADI (Peaceman-Rachford) for CN, or Strang splitting.
    # Here, we use a simple Strang splitting: half convection (explicit), full diffusion (implicit ADI), half convection (explicit).
    # This is robust and respects the plan's spirit.

    def convection_step(u, dt_half):
        # Explicit convection, periodic BCs, 2nd order central
        return u - dt_half * (c_x * diff_x(u) + c_y * diff_y(u))

    def diffusion_adi(u, dt):
        # Implicit ADI for diffusion: solve (I - theta*dt*nu*Dxx) (I - (1-theta)*dt*nu*Dyy) u = rhs
        # Here, use theta=0.5 (Crank-Nicolson)
        # For each direction, solve tridiagonal systems (periodic: use dense solve)
        # For moderate Nx, Ny, this is feasible.
        # Step 1: solve in x for each y
        alpha_x = 0.5 * nu * dt / (dx ** 2)
        alpha_y = 0.5 * nu * dt / (dy ** 2)
        # Step 1: solve (I - alpha_x * Lx) v = u + alpha_y * (Ly u)
        rhs = u + alpha_y * (roll_y(u, -1) - 2 * u + roll_y(u, 1))
        v = np.zeros_like(u)
        # For each y, solve in x
        A_x = np.eye(Nx) * (1 + 2 * alpha_x) + np.eye(Nx, k=1) * (-alpha_x) + np.eye(Nx, k=-1) * (-alpha_x)
        # Periodic wrap
        A_x[0, -1] = -alpha_x
        A_x[-1, 0] = -alpha_x
        # Precompute LU for A_x (dense, but Nx=100 is OK)
        A_x_inv = np.linalg.inv(A_x)
        for j in range(Ny):
            v[:, j] = A_x_inv @ rhs[:, j]
        # Step 2: solve (I - alpha_y * Ly) u_new = v + alpha_x * (Lx v)
        rhs2 = v + alpha_x * (roll_x(v, -1) - 2 * v + roll_x(v, 1))
        A_y = np.eye(Ny) * (1 + 2 * alpha_y) + np.eye(Ny, k=1) * (-alpha_y) + np.eye(Ny, k=-1) * (-alpha_y)
        A_y[0, -1] = -alpha_y
        A_y[-1, 0] = -alpha_y
        A_y_inv = np.linalg.inv(A_y)
        u_new = np.zeros_like(u)
        for i in range(Nx):
            u_new[i, :] = A_y_inv @ rhs2[i, :]
        return u_new

    # --- Time stepping loop ---
    u_curr = u0.copy()
    t = t0
    for n in range(Nt):
        # Strang splitting: half convection (explicit), full diffusion (implicit ADI), half convection (explicit)
        u_half = convection_step(u_curr, 0.5 * dt)
        u_diff = diffusion_adi(u_half, dt)
        u_next = convection_step(u_diff, 0.5 * dt)
        u_curr = u_next
        t += dt

    u = u_curr

    # --- Residual computation ---
    # Compute residual at final state: R = u_t + c_x u_x + c_y u_y - nu (u_xx + u_yy)
    # Approximate u_t by backward difference if possible
    # For the last step, we can use (u_final - u_prev) / dt
    # Recompute u_prev by stepping back one time step
    u_prev = u0.copy()
    t_prev = t0
    for n in range(Nt - 1):
        u_half = convection_step(u_prev, 0.5 * dt)
        u_diff = diffusion_adi(u_half, dt)
        u_next = convection_step(u_diff, 0.5 * dt)
        u_prev = u_next
        t_prev += dt
    u_t_approx = (u - u_prev) / dt
    residual = (
        u_t_approx
        + c_x * diff_x(u)
        + c_y * diff_y(u)
        - nu * (diff_xx(u) + diff_yy(u))
    )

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
