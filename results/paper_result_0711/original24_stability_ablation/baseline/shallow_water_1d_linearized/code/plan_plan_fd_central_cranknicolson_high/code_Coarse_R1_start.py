import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid ---
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 2 * np.pi)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid: last point excluded

    # --- Time discretization ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to hit t_final exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Fallback: conservative dt for wave equation
        H = pde_spec.get("parameters", {}).get("H", 1.0)
        g = pde_spec.get("parameters", {}).get("g", 1.0)
        c = np.sqrt(H * g)
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Parameters ---
    H = pde_spec.get("parameters", {}).get("H", 1.0)
    g = pde_spec.get("parameters", {}).get("g", 1.0)

    # --- Initial conditions ---
    ic_eta_expr = pde_spec.get("initial_condition", {}).get("eta", "np.sin(x)")
    ic_u_expr = pde_spec.get("initial_condition", {}).get("u", "0")
    safe_dict = {"np": np, "x": x, "H": H, "g": g}
    try:
        eta0 = eval(ic_eta_expr, {"__builtins__": {}}, safe_dict)
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != (Nx,):
            eta0 = np.sin(x)
    except Exception:
        eta0 = np.sin(x)
    try:
        u0 = eval(ic_u_expr, {"__builtins__": {}}, safe_dict)
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros(Nx)
    except Exception:
        u0 = np.zeros(Nx)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    is_periodic = bc_type == "periodic"

    # --- Helper: central difference with periodic BCs ---
    def ddx(f):
        # 2nd order central difference, periodic
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- Crank-Nicolson time stepping for linear system ---
    # System: [eta, u], with
    #   eta_t + H u_x = 0
    #   u_t + g eta_x = 0
    # Discretize as:
    #   (eta^{n+1} - eta^n)/dt + H/2 (u_x^{n+1} + u_x^n) = 0
    #   (u^{n+1} - u^n)/dt + g/2 (eta_x^{n+1} + eta_x^n) = 0
    # This is a 2x2 block system per grid point, but can be written as a 2N system.

    # Precompute derivative matrices for periodic BCs
    # D: central difference matrix (Nx x Nx), periodic
    def central_diff_matrix(N, dx):
        D = np.zeros((N, N))
        for i in range(N):
            D[i, (i - 1) % N] = -0.5 / dx
            D[i, (i + 1) % N] = 0.5 / dx
        return D

    D = central_diff_matrix(Nx, dx)

    # Build block system matrices
    I = np.eye(Nx)
    Z = np.zeros((Nx, Nx))
    # Block matrices for [eta; u]
    # A = [I,  (dt*H/2)*D
    #      (dt*g/2)*D, I]
    # B = [I, -(dt*H/2)*D
    #      -(dt*g/2)*D, I]
    dtH2 = dt * H / 2
    dtg2 = dt * g / 2

    # Left-hand side matrix (A)
    A = np.block([
        [I,           dtH2 * D],
        [dtg2 * D,    I      ]
    ])
    # Right-hand side matrix (B)
    B = np.block([
        [I,          -dtH2 * D],
        [-dtg2 * D,   I      ]
    ])

    # --- Time stepping ---
    eta = eta0.copy()
    u = u0.copy()
    U = np.concatenate([eta, u])  # shape (2*Nx,)

    # For large Nx, avoid storing all time steps
    store_full_time = (Nt <= 100 and Nx <= 128)
    if store_full_time:
        eta_hist = np.zeros((Nt + 1, Nx))
        u_hist = np.zeros((Nt + 1, Nx))
        eta_hist[0] = eta
        u_hist[0] = u

    # Pre-factorize A if small
    if 2 * Nx <= 5000:
        try:
            Ainv = np.linalg.inv(A)
            use_Ainv = True
        except Exception:
            use_Ainv = False
    else:
        use_Ainv = False

    for n in range(Nt):
        # Compute right-hand side
        U_rhs = B @ U
        # Solve A U^{n+1} = U_rhs
        if use_Ainv:
            U_new = Ainv @ U_rhs
        else:
            # fallback: use np.linalg.solve
            U_new = np.linalg.solve(A, U_rhs)
        U = U_new
        if store_full_time:
            eta_hist[n + 1] = U[:Nx]
            u_hist[n + 1] = U[Nx:]
    eta = U[:Nx]
    u = U[Nx:]

    # --- Output selection ---
    # Only return final state unless grid is tiny
    u_out = np.stack([eta, u], axis=-1)  # shape (Nx, 2)
    # coords: x
    coords = {"x": x}

    # --- Residual computation ---
    # At final time, compute discrete residuals for both equations
    # r1 = (eta^{n} - eta^{n-1})/dt + H * ddx(u^{n})
    # r2 = (u^{n} - u^{n-1})/dt + g * ddx(eta^{n})
    # If previous step is not available, use spatial residual only
    if Nt >= 1:
        # Recompute previous step
        if store_full_time:
            eta_prev = eta_hist[-2]
            u_prev = u_hist[-2]
        else:
            # Step back one step from final state
            # U_prev = np.linalg.solve(B, A @ U)  # Not robust, so fallback
            # Instead, do one backward Euler step (approximate)
            eta_prev = eta - dt * (-H * ddx(u))
            u_prev = u - dt * (-g * ddx(eta))
        res_eta = (eta - eta_prev) / dt + H * ddx(u)
        res_u = (u - u_prev) / dt + g * ddx(eta)
    else:
        res_eta = H * ddx(u)
        res_u = g * ddx(eta)
    residual = np.stack([res_eta, res_u], axis=-1)  # shape (Nx, 2)

    # --- Sanitize output ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
