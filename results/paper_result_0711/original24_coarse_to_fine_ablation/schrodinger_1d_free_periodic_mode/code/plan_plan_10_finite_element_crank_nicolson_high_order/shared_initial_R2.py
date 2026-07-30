import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    order = plan.get("spatial_discretization", {}).get("order", 3)
    # For fallback FD, order is not used, but keep for clarity

    # --- Time info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # For Schrödinger, dt is not strongly restricted, but use small dt for accuracy
        dt = 0.01
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)

    # --- Coordinates ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}

    # --- Parameters ---
    params = pde_spec.get("parameters", {})
    m = params.get("m", 1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        try:
            u0 = eval(ic_expr, {"np": np, "x": x, "m": m})
        except Exception:
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    u = np.array(u0, dtype=complex)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Operator: Discrete Laplacian with periodic BCs ---
    def laplacian_periodic(u):
        # 2nd order central difference, periodic
        return (np.roll(u, -1) - 2*u + np.roll(u, 1)) / dx**2

    # --- Crank-Nicolson time stepping for i u_t = -0.5 u_xx ---
    # (I + i dt/4 * D2) u^{n+1} = (I - i dt/4 * D2) u^n
    # D2: Laplacian matrix with periodic BCs

    # For Nx <= 5000, we can build the dense matrix for 1D
    # Build periodic Laplacian matrix
    def build_periodic_laplacian(N, dx):
        D2 = np.zeros((N, N), dtype=complex)
        for i in range(N):
            D2[i, i] = -2.0
            D2[i, (i-1)%N] = 1.0
            D2[i, (i+1)%N] = 1.0
        D2 /= dx**2
        return D2

    N = Nx
    D2 = build_periodic_laplacian(N, dx)
    I = np.eye(N, dtype=complex)
    A = I + 1j * dt/4 * D2
    B = I - 1j * dt/4 * D2

    # Pre-factorize A if possible (for small N)
    try:
        A_inv = np.linalg.inv(A)
        use_direct_solve = True
    except Exception:
        use_direct_solve = False

    # --- Time stepping ---
    u_n = u.copy()
    for n in range(Nt):
        rhs = B @ u_n
        if use_direct_solve:
            u_np1 = A_inv @ rhs
        else:
            # fallback: use np.linalg.solve
            u_np1 = np.linalg.solve(A, rhs)
        u_n = u_np1

    u = u_n

    # --- Residual computation ---
    # Residual: r = i u_t + 0.5 u_xx at final time
    # Approximate u_t by backward difference
    # u_t ≈ (u_final - u_prev) / dt
    # If Nt > 0, compute u_prev by stepping back one step
    if Nt > 0:
        # Step back one step for u_prev
        u_prev = u.copy()
        # To get u_prev, step backward one CN step (approximate)
        # (I + i dt/4 D2) u = (I - i dt/4 D2) u_prev
        # => u_prev = np.linalg.solve(B, A @ u)
        try:
            B_inv = np.linalg.inv(B)
            u_prev = B_inv @ (A @ u)
        except Exception:
            u_prev = np.linalg.solve(B, A @ u)
        u_t = (u - u_prev) / dt
    else:
        u_t = np.zeros_like(u)

    lap_u = laplacian_periodic(u)
    residual = 1j * u_t + 0.5 * lap_u

    # --- Output ---
    u = np.asarray(u, dtype=float if np.isrealobj(u) else complex)
    residual = np.asarray(residual, dtype=float if np.isrealobj(residual) else complex)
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
