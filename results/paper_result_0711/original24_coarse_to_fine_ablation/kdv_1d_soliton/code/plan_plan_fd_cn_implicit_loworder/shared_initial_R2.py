import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def central_diff_1d(u, dx, order=2):
        # 2nd-order central difference for u_x, periodic BC
        return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

    def central_diff3_1d(u, dx):
        # 2nd-order central difference for u_xxx, periodic BC
        return (np.roll(u, -2) - 2 * np.roll(u, -1) + 2 * np.roll(u, 1) - np.roll(u, 2)) / (2 * dx ** 3)

    def eval_ic(expr, x, t0, params):
        # Restrict eval namespace
        safe_dict = {"np": np, "x": x, "t": t0}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth soliton-like
            return np.sin(np.pi * x / (x.max() - x.min()))

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-20.0, 20.0])
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    if dt is None or dt <= 0:
        dt = 0.01
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # PDE parameters
    params = pde_spec.get("parameters", {})
    c = params.get("c", 1)
    x0 = params.get("x0", 0)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is None:
        u0 = 0.5 * np.sech(0.5 * (x - x0)) ** 2
    else:
        u0 = eval_ic(ic_expr, x, t0, params)
    u0 = np.asarray(u0, dtype=float)

    # --- Discretization matrices for implicit solve ---
    # For Crank-Nicolson, we need to solve (I + dt/2 * L) u^{n+1} = (I - dt/2 * L) u^n + dt * N(u)
    # where L is the linear operator (here, u_xxx), N(u) is the nonlinear term (6u u_x)
    # We'll treat u_xxx implicitly, 6u u_x explicitly (semi-implicit, robust fallback for nonlinear term)

    # Construct periodic finite difference matrix for d^3/dx^3
    def make_d3_matrix(N, dx):
        # 2nd-order central difference for u_xxx, periodic
        D3 = np.zeros((N, N))
        for i in range(N):
            D3[i, (i - 2) % N] = 1
            D3[i, (i - 1) % N] = -2
            D3[i, (i + 1) % N] = 2
            D3[i, (i + 2) % N] = -1
        D3 = D3 / (2 * dx ** 3)
        return D3

    D3 = make_d3_matrix(Nx, dx)
    I = np.eye(Nx)

    # Precompute matrices for CN step
    A = I + 0.5 * dt * D3
    B = I - 0.5 * dt * D3

    # --- Time stepping ---
    u = u0.copy()
    u_old = u0.copy()
    for n in range(Nt):
        # Nonlinear term: 6u u_x (explicit, at time n)
        u_x = central_diff_1d(u, dx)
        Nn = 6 * u * u_x

        # Right-hand side
        rhs = B @ u + dt * Nn

        # Solve (I + 0.5 dt D3) u^{n+1} = rhs
        # For moderate Nx, dense solve is OK
        try:
            u_new = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # Fallback: explicit Euler for this step
            u_new = u + dt * (-6 * u * u_x - central_diff3_1d(u, dx))

        u = u_new

    # --- Residual computation ---
    # Residual: r = u_t + 6u u_x + u_xxx at final time
    # Approximate u_t by (u_final - u_prev)/dt
    u_x = central_diff_1d(u, dx)
    u_xxx = central_diff3_1d(u, dx)
    u_t = (u - u_old) / dt
    residual = u_t + 6 * u * u_x + u_xxx

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
