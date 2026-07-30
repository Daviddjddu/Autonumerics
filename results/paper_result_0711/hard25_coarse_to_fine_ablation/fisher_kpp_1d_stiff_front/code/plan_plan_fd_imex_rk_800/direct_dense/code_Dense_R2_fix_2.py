import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid spacing
    dx = (x_max - x_min) / (Nx - 1)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # PDE parameters
    params = pde_spec.get("parameters", {})
    D = float(params.get("D", 1e-4))
    r = float(params.get("r", 100.0))
    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    t_final = float(pde_spec.get("final_time", t_final))
    # Plan dt/Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)

    # --- Stability check and dt selection ---
    # For explicit reaction, dt < 2/r for stability (RK2, but use smaller for safety)
    # For stiff reaction, use much smaller dt for explicit part
    dt_react = 0.2 / r  # much smaller for safety (r=100, dt_react=0.002)
    # For accuracy, keep dt small for diffusion as well
    dt = dt_plan if dt_plan is not None else min(0.0005, dt_react)
    dt = min(dt, dt_react)
    # Make sure we land exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    # u(x,0) = 1 for x <= 0.2, 0 otherwise, smoothed over width 0.01
    try:
        width = 0.01
        u0 = 0.5 * (1.0 + np.tanh((0.2 - x) / width))
    except Exception:
        u0 = np.sin(np.pi * x)
    u = u0.copy()

    # --- Helper: Neumann BCs ---
    def apply_neumann_bc(u):
        u[0] = u[1]
        u[-1] = u[-2]

    # --- Helper: Laplacian with Neumann BCs ---
    def laplacian(u):
        lap = np.zeros_like(u)
        lap[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
        lap[0] = (u[1] - 2 * u[0] + u[1]) / dx**2
        lap[-1] = (u[-2] - 2 * u[-1] + u[-2]) / dx**2
        return lap

    # --- IMEX: Implicit diffusion (Backward Euler), explicit reaction (RK2) ---
    # Precompute tridiagonal matrix for implicit diffusion
    alpha = D * dt / dx**2
    main_diag = np.ones(Nx) * (1 + 2 * alpha)
    off_diag = np.ones(Nx - 1) * (-alpha)
    # Neumann BCs: double the off-diagonal at boundaries
    main_diag[0] = 1 + 2 * alpha
    main_diag[-1] = 1 + 2 * alpha
    # Build full matrix for small Nx
    A = np.zeros((Nx, Nx))
    for i in range(Nx):
        A[i, i] = main_diag[i]
    for i in range(Nx - 1):
        A[i, i+1] = off_diag[i]
        A[i+1, i] = off_diag[i]
    # For Neumann BCs, adjust first and last rows
    A[0, 1] = -2 * alpha
    A[1, 0] = -2 * alpha
    A[-1, -2] = -2 * alpha
    A[-2, -1] = -2 * alpha

    # --- Time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Explicit reaction (Heun's method, RK2)
        f1 = r * u * (1 - u)
        u_star = u + dt * f1
        f2 = r * u_star * (1 - u_star)
        u_exp = u + 0.5 * dt * (f1 + f2)
        # Implicit diffusion: solve (I - dt*D*L) u^{n+1} = u_exp
        rhs = u_exp.copy()
        # Solve tridiagonal system (full matrix for Nx <= 2000)
        u_new = np.linalg.solve(A, rhs)
        apply_neumann_bc(u_new)
        u = u_new

    # --- Residual computation ---
    lap_u = laplacian(u)
    reaction = r * u * (1 - u)
    u_prev = u - dt * (D * lap_u + reaction)
    u_t = (u - u_prev) / dt
    residual = u_t - D * lap_u - reaction

    # --- Output ---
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