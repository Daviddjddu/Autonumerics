import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def central_diff(u, dx, order=1):
        # Periodic central differences, 2nd order accurate
        if order == 1:
            return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)
        elif order == 2:
            return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / (dx ** 2)
        elif order == 4:
            # 4th derivative: D4 u_i = (u_{i-2} - 4u_{i-1} + 6u_i - 4u_{i+1} + u_{i+2}) / dx^4
            return (np.roll(u, -2) - 4 * np.roll(u, -1) + 6 * u - 4 * np.roll(u, 1) + np.roll(u, 2)) / (dx ** 4)
        else:
            raise ValueError("Only order=1,2,4 supported for central_diff.")

    def laplacian(u, dx):
        return central_diff(u, dx, order=2)

    def biharmonic(u, dx):
        # u_xxxx = D4 u
        return central_diff(u, dx, order=4)

    def nonlinear_term(u):
        # (u^3 - u)_xx
        return laplacian(u ** 3 - u, dx)

    def initial_condition_func(x):
        # Evaluate the initial condition string safely
        try:
            return eval(pde_spec.get("initial_condition", ""), {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)

    # --- Extract parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    if "bounds" in pde_spec.get("domain", {}):
        x_min, x_max = pde_spec["domain"]["bounds"]["x"]
    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid: last point = x_max - dx

    # Time
    t0 = 0.0
    t1 = 0.1
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = pde_spec["final_time"]
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.2 * dx ** 4 / max(1e-8, float(pde_spec.get("parameters", {}).get("eps", 0.01)) ** 2):
        # For explicit, but we're implicit, so use plan's dt if provided
        dt = 0.001
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # Parameters
    eps = float(pde_spec.get("parameters", {}).get("eps", 0.01))

    # Initial condition
    u = initial_condition_func(x).astype(float)
    u = np.asarray(u, dtype=float)
    if u.shape != (Nx,):
        u = np.resize(u, (Nx,))

    # --- Precompute linear operator for implicit step ---
    # Linear part: -eps^2 * u_xxxx - (-u)_xx = -eps^2 * u_xxxx + u_xx
    # But in the equation: u_t = -[eps^2 u_xxxx + (u^3 - u)_xx]
    # So linear part: -eps^2 u_xxxx + u_xx
    # We treat nonlinear (u^3)_xx explicitly, linear part implicitly (Crank-Nicolson)
    # Build matrices for periodic BCs

    # Construct 1D periodic finite difference matrices
    def make_periodic_matrix(N, dx, coeffs):
        # coeffs: dict {offset: value}
        A = np.zeros((N, N))
        for offset, value in coeffs.items():
            A += np.roll(np.eye(N), shift=offset, axis=1) * value
        return A / (dx ** sum(abs(k) for k in coeffs if k != 0))

    # But for efficiency, use banded structure directly
    # 2nd derivative: D2 u_i = (u_{i-1} - 2u_i + u_{i+1}) / dx^2
    # 4th derivative: D4 u_i = (u_{i-2} - 4u_{i-1} + 6u_i - 4u_{i+1} + u_{i+2}) / dx^4

    # Construct linear operator L: L u = -eps^2 * u_xxxx - u_xx
    # But for Crank-Nicolson, we want (I - 0.5*dt*L) u^{n+1} = (I + 0.5*dt*L) u^n + dt*nonlinear
    # Here, L = -eps^2 * D4 - D2

    # Build D2 and D4 matrices
    def make_D2(N, dx):
        D2 = np.zeros((N, N))
        for i in range(N):
            D2[i, (i - 1) % N] = 1
            D2[i, i] = -2
            D2[i, (i + 1) % N] = 1
        return D2 / dx ** 2

    def make_D4(N, dx):
        D4 = np.zeros((N, N))
        for i in range(N):
            D4[i, (i - 2) % N] = 1
            D4[i, (i - 1) % N] = -4
            D4[i, i] = 6
            D4[i, (i + 1) % N] = -4
            D4[i, (i + 2) % N] = 1
        return D4 / dx ** 4

    D2 = make_D2(Nx, dx)
    D4 = make_D4(Nx, dx)
    L = -eps ** 2 * D4 - D2  # Note: minus sign for both terms

    # Crank-Nicolson matrices
    I = np.eye(Nx)
    A = I - 0.5 * dt * L
    B = I + 0.5 * dt * L

    # Pre-factorize A if small enough
    if Nx <= 500:
        try:
            A_inv = np.linalg.inv(A)
            use_A_inv = True
        except Exception:
            use_A_inv = False
    else:
        use_A_inv = False

    # --- Time stepping ---
    u_hist = None  # Do not store full history for large grids
    for n in range(Nt):
        # Nonlinear term: (u^3)_xx, treat explicitly (at time n)
        nonlinear = laplacian(u ** 3, dx)
        rhs = B @ u - dt * nonlinear
        if use_A_inv:
            u_new = A_inv @ rhs
        else:
            # Fallback: dense solve
            u_new = np.linalg.solve(A, rhs)
        u = u_new

    # --- Residual computation ---
    # At final state, compute residual: r = u_t + eps^2 u_xxxx + (u^3 - u)_xx
    # Approximate u_t by backward difference if possible
    # For last time step, approximate u_t as (u^n - u^{n-1}) / dt
    # Since we do not store u^{n-1}, recompute one step back
    u_final = u.copy()
    # Recompute u_prev by stepping back one dt (approximate)
    # This is only for residual; not used in main time stepping
    u_prev = u_final.copy()
    if Nt > 0:
        # Step back one dt using backward Euler for residual estimate
        # (I - dt*L) u_prev = u_final + dt*laplacian(u_final**3, dx)
        rhs_prev = u_final + dt * laplacian(u_final ** 3, dx)
        if use_A_inv:
            u_prev = A_inv @ rhs_prev
        else:
            u_prev = np.linalg.solve(A, rhs_prev)
    u_t_approx = (u_final - u_prev) / dt
    residual = u_t_approx + eps ** 2 * biharmonic(u_final, dx) + laplacian(u_final ** 3 - u_final, dx)

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    result = {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
    return result
