import numpy as np

def solve_pde(pde_spec, plan=None):
    """
    NumPy-only finite-difference solver for the supplied 2D linear
    reaction-diffusion Dirichlet problem.

    Returns
    -------
    dict with keys:
        u        : array, shape (nt, nx, ny)
        coords   : dict containing x, y, t
        residual : array, same shape as u
        t        : time array, included for convenience
    """
    if plan is None:
        plan = {}

    # -----------------------------
    # Parse problem data
    # -----------------------------
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_min, y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min = float(x_min)
    x_max = float(x_max)
    y_min = float(y_min)
    y_max = float(y_max)

    if "t_span" in pde_spec:
        t0, tf = pde_spec["t_span"]
    else:
        t0 = 0.0
        tf = pde_spec.get("final_time", 0.0)
    t0 = float(t0)
    tf = float(tf)

    # -----------------------------
    # Choose grid and stable timestep
    # -----------------------------
    # A moderately fine grid gives a robust direct solution while keeping
    # the explicit scheme inexpensive for this short final time.
    nx = int(plan.get("nx", 65)) if isinstance(plan, dict) else 65
    ny = int(plan.get("ny", 65)) if isinstance(plan, dict) else 65
    nx = max(nx, 5)
    ny = max(ny, 5)

    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)

    dx = (x_max - x_min) / (nx - 1)
    dy = (y_max - y_min) / (ny - 1)

    T = tf - t0
    if T < 0:
        raise ValueError("Final time must be greater than or equal to initial time.")

    if T == 0.0:
        nsteps = 0
        t = np.array([t0], dtype=float)
    else:
        # Explicit Euler stability estimate for 2D diffusion:
        # D*dt*(1/dx^2 + 1/dy^2) <= 1/2, with extra safety for reaction.
        diff_denom = D * (1.0 / dx**2 + 1.0 / dy**2)
        if diff_denom > 0.0:
            dt_diff = 0.45 / (2.0 * diff_denom)
        else:
            dt_diff = T

        if r > 0.0:
            dt_react = 0.1 / r
        else:
            dt_react = T

        dt_target = min(dt_diff, dt_react, T)
        if isinstance(plan, dict) and "dt" in plan:
            dt_target = min(float(plan["dt"]), dt_target)

        nsteps = int(np.ceil(T / dt_target))
        nsteps = max(nsteps, 1)
        t = np.linspace(t0, tf, nsteps + 1)
    nt = nsteps + 1

    # -----------------------------
    # Initial condition
    # -----------------------------
    X, Y = np.meshgrid(x, y, indexing="ij")
    ic_expr = pde_spec.get("initial_condition", "0.0")

    safe_globals = {
        "__builtins__": {},
        "np": np,
        "numpy": np,
        "sin": np.sin,
        "cos": np.cos,
        "exp": np.exp,
        "sqrt": np.sqrt,
        "pi": np.pi,
    }
    safe_locals = {
        "x": X,
        "y": Y,
        "X": X,
        "Y": Y,
        "t": t0,
        "D": D,
        "r": r,
    }

    if isinstance(ic_expr, str):
        u0 = eval(ic_expr, safe_globals, safe_locals)
    else:
        u0 = ic_expr

    u0 = np.asarray(u0, dtype=float)
    if u0.shape == ():
        u0 = np.full((nx, ny), float(u0))
    elif u0.shape != (nx, ny):
        u0 = np.broadcast_to(u0, (nx, ny)).astype(float).copy()

    # -----------------------------
    # Boundary condition
    # -----------------------------
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "dirichlet").lower()
    bc_values = bc.get("values", {})
    bc_value = float(bc_values.get("u", 0.0))

    if bc_type != "dirichlet":
        raise NotImplementedError("This solver implementation supports Dirichlet boundary conditions.")

    def apply_dirichlet(a):
        a[0, :] = bc_value
        a[-1, :] = bc_value
        a[:, 0] = bc_value
        a[:, -1] = bc_value

    apply_dirichlet(u0)

    # -----------------------------
    # Time integration: explicit stable finite differences
    # -----------------------------
    u = np.empty((nt, nx, ny), dtype=float)
    u[0] = u0

    if nsteps > 0:
        for n in range(nsteps):
            dt = t[n + 1] - t[n]
            un = u[n]
            unew = u[n + 1]

            unew[:, :] = un

            lap = (
                (un[2:, 1:-1] - 2.0 * un[1:-1, 1:-1] + un[:-2, 1:-1]) / dx**2
                + (un[1:-1, 2:] - 2.0 * un[1:-1, 1:-1] + un[1:-1, :-2]) / dy**2
            )

            unew[1:-1, 1:-1] = un[1:-1, 1:-1] + dt * (
                D * lap + r * un[1:-1, 1:-1]
            )

            apply_dirichlet(unew)

    # -----------------------------
    # Residual computation
    # residual = u_t - D*(u_xx + u_yy) - r*u
    # For boundary nodes, report boundary-condition residual u - bc_value.
    # -----------------------------
    residual = np.zeros_like(u)

    for n in range(nt):
        if nt == 1:
            ut = np.zeros((nx - 2, ny - 2), dtype=float)
        elif n == 0:
            dt = t[1] - t[0]
            ut = (u[1, 1:-1, 1:-1] - u[0, 1:-1, 1:-1]) / dt
        elif n == nt - 1:
            dt = t[-1] - t[-2]
            ut = (u[-1, 1:-1, 1:-1] - u[-2, 1:-1, 1:-1]) / dt
        else:
            dt = t[n + 1] - t[n - 1]
            ut = (u[n + 1, 1:-1, 1:-1] - u[n - 1, 1:-1, 1:-1]) / dt

        lap = (
            (u[n, 2:, 1:-1] - 2.0 * u[n, 1:-1, 1:-1] + u[n, :-2, 1:-1]) / dx**2
            + (u[n, 1:-1, 2:] - 2.0 * u[n, 1:-1, 1:-1] + u[n, 1:-1, :-2]) / dy**2
        )

        residual[n, 1:-1, 1:-1] = ut - D * lap - r * u[n, 1:-1, 1:-1]

        residual[n, 0, :] = u[n, 0, :] - bc_value
        residual[n, -1, :] = u[n, -1, :] - bc_value
        residual[n, :, 0] = u[n, :, 0] - bc_value
        residual[n, :, -1] = u[n, :, -1] - bc_value

    coords = {
        "x": x,
        "y": y,
        "t": t,
    }

    return {
        "u": u,
        "coords": coords,
        "t": t,
        "residual": residual,
    }
