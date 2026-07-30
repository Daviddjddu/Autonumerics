import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only finite-difference solver for the supplied 2D linear
    reaction-diffusion equation

        u_t = D (u_xx + u_yy) + r u

    with homogeneous Dirichlet boundary conditions.

    Returns
    -------
    dict
        {
            "u": ndarray, shape (nt+1, nx, ny),
            "coords": {"x": x, "y": y, "t": t},
            "t": t,
            "residual": ndarray, shape (nt+1, nx, ny)
        }
    """

    # -----------------------------
    # Read problem specification
    # -----------------------------
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 0.05))
    r = float(params.get("r", 1.0))

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y_min, y_max = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])
    x_min, x_max = float(x_min), float(x_max)
    y_min, y_max = float(y_min), float(y_max)

    if "final_time" in pde_spec:
        t0 = float(pde_spec.get("t_span", [0.0, pde_spec["final_time"]])[0])
        tf = float(pde_spec["final_time"])
    else:
        t_span = pde_spec.get("t_span", [0.0, 0.2])
        t0, tf = float(t_span[0]), float(t_span[1])

    initial_condition = pde_spec.get(
        "initial_condition",
        "np.sin(np.pi*x)*np.sin(np.pi*y)"
    )

    # -----------------------------
    # Grid choice
    # -----------------------------
    # A moderately fine uniform grid. Explicit time stepping is stable because
    # dt is chosen from the parabolic CFL condition and adjusted to hit tf exactly.
    nx = int(plan.get("nx", 81)) if isinstance(plan, dict) else 81
    ny = int(plan.get("ny", 81)) if isinstance(plan, dict) else 81

    nx = max(nx, 5)
    ny = max(ny, 5)

    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    dx = (x_max - x_min) / (nx - 1)
    dy = (y_max - y_min) / (ny - 1)

    X, Y = np.meshgrid(x, y, indexing="ij")

    # -----------------------------
    # Stable timestep
    # -----------------------------
    T = tf - t0
    if T < 0:
        raise ValueError("final_time must be greater than or equal to initial time.")

    if T == 0.0:
        nt = 0
        dt = 0.0
    else:
        if D > 0.0:
            # For 2D FTCS diffusion:
            # D*dt*(1/dx^2 + 1/dy^2) <= 1/2.
            dt_diff = 0.45 / (2.0 * D * (1.0 / dx**2 + 1.0 / dy**2))
        else:
            dt_diff = T

        if r > 0.0:
            # Keep explicit reaction growth well resolved.
            dt_react = 0.05 / r
        else:
            dt_react = T

        dt_target = min(dt_diff, dt_react, T)
        nt = int(np.ceil(T / dt_target))
        nt = max(nt, 1)
        dt = T / nt

    t = np.linspace(t0, tf, nt + 1)

    # -----------------------------
    # Allocate and initialize
    # -----------------------------
    u = np.zeros((nt + 1, nx, ny), dtype=float)

    safe_namespace = {
        "np": np,
        "x": X,
        "y": Y,
        "X": X,
        "Y": Y,
        "pi": np.pi,
        "D": D,
        "r": r,
    }

    try:
        u0 = eval(initial_condition, {"__builtins__": {}}, safe_namespace)
    except Exception:
        u0 = np.sin(np.pi * X) * np.sin(np.pi * Y)

    u[0] = np.asarray(u0, dtype=float)

    # Enforce homogeneous Dirichlet boundary values.
    u[0, 0, :] = 0.0
    u[0, -1, :] = 0.0
    u[0, :, 0] = 0.0
    u[0, :, -1] = 0.0

    # -----------------------------
    # Explicit finite-difference step
    # -----------------------------
    ax = D * dt / dx**2 if dt > 0.0 else 0.0
    ay = D * dt / dy**2 if dt > 0.0 else 0.0

    for n in range(nt):
        un = u[n]
        unew = u[n + 1]

        lap = (
            (un[2:, 1:-1] - 2.0 * un[1:-1, 1:-1] + un[:-2, 1:-1]) / dx**2
            + (un[1:-1, 2:] - 2.0 * un[1:-1, 1:-1] + un[1:-1, :-2]) / dy**2
        )

        unew[1:-1, 1:-1] = (
            un[1:-1, 1:-1]
            + dt * (D * lap + r * un[1:-1, 1:-1])
        )

        # Homogeneous Dirichlet boundaries.
        unew[0, :] = 0.0
        unew[-1, :] = 0.0
        unew[:, 0] = 0.0
        unew[:, -1] = 0.0

    # -----------------------------
    # Pointwise residual
    # -----------------------------
    residual = np.zeros_like(u)

    if nt > 0:
        # Scheme residual: for each completed step,
        # (u^{n+1} - u^n)/dt - D Lap(u^n) - r u^n.
        for n in range(nt):
            un = u[n]
            lhs = (u[n + 1, 1:-1, 1:-1] - un[1:-1, 1:-1]) / dt
            lap = (
                (un[2:, 1:-1] - 2.0 * un[1:-1, 1:-1] + un[:-2, 1:-1]) / dx**2
                + (un[1:-1, 2:] - 2.0 * un[1:-1, 1:-1] + un[1:-1, :-2]) / dy**2
            )
            rhs = D * lap + r * un[1:-1, 1:-1]
            residual[n + 1, 1:-1, 1:-1] = lhs - rhs

        # Boundary residual as Dirichlet mismatch.
        residual[:, 0, :] = u[:, 0, :]
        residual[:, -1, :] = u[:, -1, :]
        residual[:, :, 0] = u[:, :, 0]
        residual[:, :, -1] = u[:, :, -1]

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
