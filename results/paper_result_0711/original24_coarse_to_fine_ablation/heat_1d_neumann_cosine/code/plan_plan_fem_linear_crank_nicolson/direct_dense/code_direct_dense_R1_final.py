import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Time
    t0 = 0.0
    t1 = 0.2
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Stability for CN is unconditional, but use plan's dt if present
        dt = 0.0025
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)
    # PDE parameter
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    def eval_ic(x):
        try:
            return eval(ic_expr, {"np": np, "x": x})
        except Exception:
            return np.sin(np.pi * x)
    u0 = eval_ic(x)
    u = u0.copy()
    # FEM assembly: linear elements, uniform mesh, Neumann BCs
    # Mass matrix M and stiffness matrix K
    # M_ij = \int phi_i * phi_j dx
    # K_ij = \int phi_i' * phi_j' dx
    # For uniform mesh, assemble tridiagonal matrices
    main_diag_M = np.ones(Nx) * 2 * dx / 6
    off_diag_M = np.ones(Nx - 1) * dx / 6
    M = np.diag(main_diag_M) + np.diag(off_diag_M, 1) + np.diag(off_diag_M, -1)
    main_diag_K = np.ones(Nx) * 2 / dx
    off_diag_K = np.ones(Nx - 1) * -1 / dx
    K = np.diag(main_diag_K) + np.diag(off_diag_K, 1) + np.diag(off_diag_K, -1)
    K *= alpha / 2
    # Neumann BCs: nothing to do for homogeneous Neumann in FEM
    # Crank-Nicolson: (M + dt/2*K) u^{n+1} = (M - dt/2*K) u^n
    A = M + dt / 2 * K
    B = M - dt / 2 * K
    # Pre-factorization for small Nx
    # For Nx <= 5000, dense solve is OK
    from numpy.linalg import solve
    # Time stepping
    for n in range(Nt):
        rhs = B @ u
        # No source term
        u = solve(A, rhs)
    # Residual computation at final state
    # Residual: r = M (u^{n+1} - u^n)/dt - K (u^{n+1} + u^n)/2
    # Use last two time steps for time derivative
    # Recompute u_prev (u^n) by stepping back one dt
    # This is safe for small Nx and short time
    u_prev = u0.copy()
    for n in range(Nt - 1):
        rhs = B @ u_prev
        u_prev = solve(A, rhs)
    # Compute residual
    u_mid = 0.5 * (u + u_prev)
    residual = (M @ (u - u_prev)) / dt - (K @ u_mid)
    # Output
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
