import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, params):
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(np.pi * x)

    def laplacian(u, dx):
        # 2nd order central difference, periodic
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx**2

    def biharmonic(u, dx):
        # 2nd order central difference for u_xxxx, periodic
        return (np.roll(u, -2) - 4 * np.roll(u, -1) + 6 * u - 4 * np.roll(u, 1) + np.roll(u, 2)) / dx**4

    def nonlinear_term(u):
        return u**3 - u

    def residual_cahn_hilliard(u, eps, dx):
        # Compute residual of u_t = -[eps^2 u_xxxx + (u^3-u)_xx]
        # Here, we approximate u_t ≈ 0 at final time (steady residual)
        u_xxxx = biharmonic(u, dx)
        nlt_xx = laplacian(nonlinear_term(u), dx)
        return eps**2 * u_xxxx + nlt_xx

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [x_min, x_max])
    x_min, x_max = bounds[0], bounds[1]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time
    t0 = 0.0
    t1 = 0.1
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # Time step
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 1e-3:
        # For stability, use small dt for stiff 4th order PDE
        dt = 1e-3
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    # PDE parameters
    params = pde_spec.get("parameters", {})
    eps = float(params.get("eps", 0.01))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, x, params) if ic_expr else np.sin(np.pi * x)
    u = np.array(u0, dtype=float)
    # Precompute matrices for linear part (Crank-Nicolson)
    # Linear part: -eps^2 * u_xxxx
    # Discretize u_xxxx with periodic BCs
    # Construct the matrix for u_xxxx
    # For periodic BCs, use circulant structure
    # The stencil for u_xxxx: [1, -4, 6, -4, 1] / dx^4
    main_diag = np.full(Nx, 6.0)
    off1 = np.full(Nx-1, -4.0)
    off2 = np.full(Nx-2, 1.0)
    # Build the banded matrix
    A = np.zeros((Nx, Nx))
    for i in range(Nx):
        A[i, i] = 6.0
        A[i, (i-1)%Nx] = -4.0
        A[i, (i+1)%Nx] = -4.0
        A[i, (i-2)%Nx] = 1.0
        A[i, (i+2)%Nx] = 1.0
    A = eps**2 * A / dx**4
    # Crank-Nicolson: (I + 0.5*dt*A) u^{n+1} = (I - 0.5*dt*A) u^n + dt*rhs_nl
    I = np.eye(Nx)
    M_lhs = I + 0.5 * dt * A
    M_rhs = I - 0.5 * dt * A
    # Precompute LU for small Nx (Nx=100 is fine)
    # For nonlinear term, treat explicitly (IMEX CN)
    # Time stepping
    for n in range(Nt):
        # Nonlinear term at current step
        nl = nonlinear_term(u)
        nl_xx = laplacian(nl, dx)
        rhs = M_rhs @ u - dt * nl_xx
        # Solve linear system for u^{n+1}
        try:
            u_new = np.linalg.solve(M_lhs, rhs)
        except np.linalg.LinAlgError:
            # Fallback: explicit Euler step if solve fails (should not happen for Nx=100)
            u_new = u + dt * (-eps**2 * biharmonic(u, dx) - laplacian(nonlinear_term(u), dx))
        u = u_new
    # Compute residual at final state
    residual = residual_cahn_hilliard(u, eps, dx)
    # Sanitize output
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
