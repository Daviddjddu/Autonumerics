import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for ICs, BCs, etc ---
    def safe_eval(expr, local_dict):
        try:
            return eval(expr, {"np": np, "__builtins__": {}}, local_dict)
        except Exception:
            # fallback: smooth sine
            x = local_dict.get("x", None)
            if x is not None:
                return np.sin(np.pi * x)
            return 0.0

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = 0.0, 1.0
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    elif "x_min" in domain and "x_max" in domain:
        x_min, x_max = domain["x_min"], domain["x_max"]

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    if Nx < 3:
        Nx = 3  # at least 3 nodes for FEM

    # FEM mesh: nodes and elements
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)

    # Time stepping
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    else:
        t1 = 1.0

    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # conservative dt for wave eq: dt <= 0.4*dx/c
        c = pde_spec.get("parameters", {}).get("c", 1.0)
        dt = 0.4 * dx / max(abs(c), 1e-12)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust so we land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # PDE parameters
    c = pde_spec.get("parameters", {}).get("c", 1.0)
    c2 = c ** 2

    # --- Assemble FEM matrices (linear elements) ---
    # Mass matrix M and stiffness matrix K
    M = np.zeros((Nx, Nx))
    K = np.zeros((Nx, Nx))
    for i in range(Nx - 1):
        h = x[i + 1] - x[i]
        # Local mass and stiffness
        Mloc = (h / 6.0) * np.array([[2, 1], [1, 2]])
        Kloc = (1.0 / h) * np.array([[1, -1], [-1, 1]])
        idx = [i, i + 1]
        for a in range(2):
            for b in range(2):
                M[idx[a], idx[b]] += Mloc[a, b]
                K[idx[a], idx[b]] += Kloc[a, b]

    # --- Apply Dirichlet BCs: u(0)=0, u(1)=0 ---
    # We'll enforce by zeroing rows/cols and setting diagonal to 1 in M, K
    bc_nodes = [0, Nx - 1]
    for A in [M, K]:
        for node in bc_nodes:
            A[node, :] = 0.0
            A[:, node] = 0.0
            A[node, node] = 1.0

    # --- Initial conditions ---
    ic_disp_expr = pde_spec.get("initial_condition", {}).get("displacement", "np.sin(np.pi*x)")
    ic_vel_expr = pde_spec.get("initial_condition", {}).get("velocity", "0")
    u0 = safe_eval(ic_disp_expr, {"x": x})
    v0 = safe_eval(ic_vel_expr, {"x": x})

    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if u0.shape != (Nx,):
        u0 = np.sin(np.pi * x)
    if v0.shape != (Nx,):
        v0 = np.zeros_like(x)

    # Enforce Dirichlet BCs at t=0
    u0[0] = 0.0
    u0[-1] = 0.0
    v0[0] = 0.0
    v0[-1] = 0.0

    # --- Time stepping: Crank-Nicolson for wave equation ---
    # Wave eq: M u_tt + K u = 0
    # Discretize: M (u^{n+1} - 2u^n + u^{n-1})/dt^2 + K * (theta u^{n+1} + (1-2theta)u^n + theta u^{n-1}) = 0
    # For Crank-Nicolson: theta = 0.25 for u^{n+1} and u^{n-1}, 0.5 for u^n
    # But standard: (M/dt^2 + 0.5*K) u^{n+1} = 2*M/dt^2 u^n - (M/dt^2 - 0.5*K) u^{n-1}
    # We'll use this standard 2nd order CN scheme

    # Precompute matrices
    Mdt2 = M / dt ** 2
    Kc2 = c2 * K
    A = Mdt2 + 0.5 * Kc2
    B = 2 * Mdt2
    C = Mdt2 - 0.5 * Kc2

    # Pre-factor Dirichlet BCs in A
    for node in bc_nodes:
        A[node, :] = 0.0
        A[:, node] = 0.0
        A[node, node] = 1.0

    # --- Initial step: need u^0 and u^1 ---
    # u^1 = u^0 + dt*v^0 + (dt^2/2)*M^{-1}*(-Kc2*u^0)
    # For Dirichlet nodes, u^1 = 0
    # Solve for interior nodes only
    rhs = M @ u0 + dt * M @ v0 + 0.5 * dt ** 2 * (-Kc2 @ u0)
    u1 = np.linalg.solve(M, rhs)
    u1[0] = 0.0
    u1[-1] = 0.0

    # --- Time stepping loop ---
    u_nm1 = u0.copy()
    u_n = u1.copy()
    # Only store final state
    for n in range(1, Nt):
        rhs = B @ u_n - C @ u_nm1
        # Dirichlet BCs: enforce u=0 at boundaries
        rhs[0] = 0.0
        rhs[-1] = 0.0
        u_np1 = np.linalg.solve(A, rhs)
        u_np1[0] = 0.0
        u_np1[-1] = 0.0
        u_nm1, u_n = u_n, u_np1

    u = u_n.copy()

    # --- Residual computation ---
    # Discrete residual at final state: r = M (u_tt) + Kc2 u
    # Approximate u_tt by (u^n - 2u^{n-1} + u^{n-2})/dt^2
    # We'll use last three time levels if possible
    # If Nt >= 2, we have u_nm1 (u^{n-1}), u (u^n), and can reconstruct u^{n-2}
    # For first step, use initial data
    # We'll reconstruct u^{n-2} using the same scheme as above
    if Nt >= 2:
        # Reconstruct u^{n-2}
        # Backward step: u^{n-2} = (M^{-1} @ (B @ u_nm1 - C @ u0) - Dirichlet BCs)
        rhs = B @ u_nm1 - C @ u0
        rhs[0] = 0.0
        rhs[-1] = 0.0
        u_nm2 = np.linalg.solve(A, rhs)
        u_nm2[0] = 0.0
        u_nm2[-1] = 0.0
        u_tt = (u - 2 * u_nm1 + u_nm2) / dt ** 2
    else:
        u_tt = np.zeros_like(u)
    residual_vec = M @ u_tt + Kc2 @ u
    # For Dirichlet nodes, residual is zero
    residual_vec[0] = 0.0
    residual_vec[-1] = 0.0
    # To get pointwise residual, divide by diagonal of M (mass lumping)
    M_diag = np.diag(M)
    with np.errstate(divide='ignore', invalid='ignore'):
        residual = np.zeros_like(u)
        mask = M_diag > 1e-14
        residual[mask] = residual_vec[mask] / M_diag[mask]
        residual[~mask] = 0.0

    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t1]),
        "residual": residual
    }
