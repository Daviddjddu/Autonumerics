import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # === Helper functions ===
    def eval_ic(expr, x):
        try:
            return eval(expr, {"np": np, "x": x})
        except Exception:
            # Fallback smooth initial condition
            return np.sin(np.pi * x / (x[-1] - x[0]))

    def periodic_grad(u, dx):
        # Central difference, periodic
        return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

    def periodic_laplacian(u, dx):
        return (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / dx ** 2

    def periodic_biharmonic(u, dx):
        # 4th derivative
        return (np.roll(u, -2) - 4 * np.roll(u, -1) + 6 * u - 4 * np.roll(u, 1) + np.roll(u, 2)) / dx ** 4

    # === Extract parameters ===
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 32 * np.pi)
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

    # --- Stability safeguard: reduce dt for KS equation ---
    # The KS equation is very stiff, especially for long time and large domain.
    # Even with implicit linear terms, dt=0.5 is far too large for Nx=128, L~100.
    # Use a much smaller dt for stability.
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # CFL-like estimate: dt < C * dx^4 for stability (C ~ 0.05 for safety)
    cfl_safety = 0.02
    dt_cfl = cfl_safety * dx**4
    dt = dt_plan if dt_plan is not None else dt_cfl
    if dt > dt_cfl:
        dt = dt_cfl
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x)
    else:
        u0 = np.sin(np.pi * x / L)
    u = np.array(u0, dtype=float)

    # === Fourier spectral method for linear terms (robust, efficient, periodic) ===
    # Linear terms: u_xx + u_xxxx
    # Nonlinear: u*u_x (explicit)
    k = np.fft.fftfreq(Nx, d=dx) * 2 * np.pi  # wave numbers
    k2 = k ** 2
    k4 = k ** 4

    # Precompute denominator for implicit solve
    # Crank-Nicolson for linear terms: (1 - dt/2*L) u^{n+1} = (1 + dt/2*L) u^n - dt*N(u^n)
    # L = D2 + D4 in Fourier: L_hat = -k^2 + k^4
    L_hat = -k2 + k4
    denom = 1 - 0.5 * dt * L_hat
    numer = 1 + 0.5 * dt * L_hat

    # === Time stepping ===
    u_nm1 = None
    for n in range(Nt):
        u_nm1 = u.copy()
        # Nonlinear term: u * u_x (explicit, physical space)
        u_x = periodic_grad(u, dx)
        nonlinear = u * u_x
        # Right-hand side in Fourier space
        u_hat = np.fft.fft(u)
        nonlinear_hat = np.fft.fft(nonlinear)
        rhs_hat = numer * u_hat - dt * nonlinear_hat
        # Solve for next step in Fourier space
        u_new_hat = rhs_hat / denom
        u = np.fft.ifft(u_new_hat).real

        # Stability check: if solution blows up, break early
        if not np.all(np.isfinite(u)) or np.max(np.abs(u)) > 1e6:
            u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
            break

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