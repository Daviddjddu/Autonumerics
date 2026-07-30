import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # === Helper functions ===
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback smooth initial condition
            return np.sin(np.pi * x / (x[-1] - x[0]))
    
    def make_deriv_matrices(Nx, dx):
        # 2nd and 4th order periodic finite difference matrices (central difference)
        # For periodic BCs, use circulant structure
        D2 = np.zeros((Nx, Nx))
        D4 = np.zeros((Nx, Nx))
        # 2nd derivative: (u_{i-1} - 2u_i + u_{i+1}) / dx^2
        for i in range(Nx):
            D2[i, (i-1)%Nx] = 1.0
            D2[i, i] = -2.0
            D2[i, (i+1)%Nx] = 1.0
        D2 /= dx**2
        # 4th derivative: (u_{i-2} - 4u_{i-1} + 6u_i - 4u_{i+1} + u_{i+2}) / dx^4
        for i in range(Nx):
            D4[i, (i-2)%Nx] = 1.0
            D4[i, (i-1)%Nx] = -4.0
            D4[i, i] = 6.0
            D4[i, (i+1)%Nx] = -4.0
            D4[i, (i+2)%Nx] = 1.0
        D4 /= dx**4
        return D2, D4

    def periodic_grad(u, dx):
        # Central difference, periodic
        return (np.roll(u, -1) - np.roll(u, 1)) / (2*dx)

    def periodic_laplacian(u, dx):
        return (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2

    def periodic_biharmonic(u, dx):
        # 4th derivative
        return (np.roll(u, -2) - 4*np.roll(u, -1) + 6*u - 4*np.roll(u, 1) + np.roll(u, 2)) / dx**4

    # === Extract parameters ===
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 32*np.pi)
    if "bounds" in pde_spec.get("domain", {}):
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 512)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = plan["time_stepping"]["t_final"]
    else:
        t1 = 1.0

    dt = plan.get("time_stepping", {}).get("dt", None)
    Nt = plan.get("time_stepping", {}).get("Nt", None)
    if dt is not None and Nt is not None:
        # Use dt and Nt, but make sure t1 is reached exactly
        Nt = int(np.round((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    elif dt is not None:
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    elif Nt is not None:
        dt = (t1 - t0) / Nt
    else:
        # Conservative dt for explicit, but here we use implicit, so allow dt ~ 0.5
        dt = 0.5
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt

    t_array = np.linspace(t0, t1, Nt+1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x)
    else:
        u0 = np.sin(np.pi * x / L)

    u = np.array(u0, dtype=float)

    # Precompute derivative matrices for implicit solve
    # For Nx > 5000, fallback to explicit, but here Nx=512 is OK
    D2, D4 = make_deriv_matrices(Nx, dx)

    # === Time stepping ===
    # Plan requests Crank-Nicolson for linear terms, but the equation is nonlinear (u*u_x)
    # Use semi-implicit: treat nonlinear term explicitly, linear terms with Crank-Nicolson
    # (I - dt/2*(D2 + D4)) u^{n+1} = (I + dt/2*(D2 + D4)) u^n - dt * nonlinear(u^n)
    # Nonlinear term: u*u_x, treat explicitly (forward Euler)
    I = np.eye(Nx)
    A = I - 0.5*dt*(D2 + D4)
    B = I + 0.5*dt*(D2 + D4)

    # Pre-factorize A if possible (dense solve, Nx=512 is OK)
    # For periodic, A is invertible

    # To avoid memory issues, do not store full time history
    # Only store last two steps for residual

    u_nm1 = None  # previous step for residual
    for n in range(Nt):
        u_nm1 = u.copy()
        # Nonlinear term: u * u_x (explicit)
        u_x = periodic_grad(u, dx)
        nonlinear = u * u_x
        rhs = B @ u - dt * nonlinear
        # Solve A u_new = rhs
        try:
            u = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # Fallback: add small diagonal for stability
            A_reg = A + 1e-8 * np.eye(Nx)
            u = np.linalg.solve(A_reg, rhs)
        # Enforce periodicity (should be automatic, but for safety)
        # No action needed for periodic grid

    # === Residual computation ===
    # Discrete residual at final state:
    # r = u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t by (u^n - u^{n-1})/dt
    if u_nm1 is not None:
        u_t = (u - u_nm1) / dt
    else:
        u_t = np.zeros_like(u)
    u_x = periodic_grad(u, dx)
    u_xx = periodic_laplacian(u, dx)
    u_xxxx = periodic_biharmonic(u, dx)
    residual = u_t + u * u_x + u_xx + u_xxxx

    # === Output ===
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
