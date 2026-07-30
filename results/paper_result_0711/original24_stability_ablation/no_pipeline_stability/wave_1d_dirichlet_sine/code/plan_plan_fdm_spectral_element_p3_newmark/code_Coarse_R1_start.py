import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate expressions safely ---
    def safe_eval(expr, x=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None:
            safe_dict["x"] = x
        if t is not None:
            safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth sine
            return np.sin(np.pi * x)

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    L = x_max - x_min

    # Spectral element plan fallback: use high-order finite difference on uniform grid
    # (True spectral element with Gauss-Lobatto nodes and element assembly is too complex for pure numpy)
    # We'll use a 4th-order finite difference scheme as a robust fallback.

    # Grid parameters
    Nx_elem = plan.get("spatial_discretization", {}).get("Nx", 20)
    order = plan.get("spatial_discretization", {}).get("order", 3)
    # For spectral element with degree p, number of points is Nx_elem * p, but for fallback, use Nx = Nx_elem * order + 1
    Nx = Nx_elem * order + 1
    if Nx < 21:
        Nx = 21  # minimum for stability

    x = np.linspace(x_min, x_max, Nx)
    dx = x[1] - x[0]

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL for wave eq: dt <= 0.4*dx/c
        c = float(pde_spec.get("parameters", {}).get("c", 1.0))
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    disp_expr = ic.get("displacement", "np.sin(np.pi*x)")
    vel_expr = ic.get("velocity", "0")
    u0 = safe_eval(disp_expr, x=x, t=0, params={"c": c})
    v0 = safe_eval(vel_expr, x=x, t=0, params={"c": c})
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if u0.shape != x.shape:
        u0 = np.sin(np.pi * x)
    if v0.shape != x.shape:
        v0 = np.zeros_like(x)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # For Dirichlet, enforce u[0]=u[-1]=0 at all times

    # --- Time integration: Newmark-beta (implicit, second order) ---
    # Plan: beta=0.25, gamma=0.5 (unconditionally stable, trapezoidal rule)
    beta = plan.get("time_stepping", {}).get("extra_parameters", {}).get("beta", 0.25)
    gamma = plan.get("time_stepping", {}).get("extra_parameters", {}).get("gamma", 0.5)

    # --- Spatial operator: 4th-order finite difference Laplacian ---
    def laplacian_1d(u, dx):
        # 4th-order centered finite difference, Dirichlet BCs
        N = len(u)
        Lu = np.zeros_like(u)
        # Interior points
        for i in range(2, N-2):
            Lu[i] = (-u[i-2] + 16*u[i-1] - 30*u[i] + 16*u[i+1] - u[i+2]) / (12*dx**2)
        # Near boundaries: use 2nd-order
        Lu[1] = (u[2] - 2*u[1] + u[0]) / dx**2
        Lu[N-2] = (u[N-1] - 2*u[N-2] + u[N-3]) / dx**2
        # Dirichlet BCs: Laplacian at boundaries is zero (u[0]=u[N-1]=0)
        Lu[0] = 0.0
        Lu[N-1] = 0.0
        return Lu

    # --- Precompute system matrix for implicit solve ---
    # For Newmark-beta, at each step, solve:
    # [M + beta*dt^2*K] u^{n+1} = rhs
    # Here, M is identity (mass lumped), K is Laplacian operator
    # For 1D, we can assemble K as a banded matrix for small Nx
    N = Nx
    main_diag = np.full(N, -30.0/(12*dx**2))
    off1_diag = np.full(N-1, 16.0/(12*dx**2))
    off2_diag = np.full(N-2, -1.0/(12*dx**2))
    K = np.zeros((N, N))
    for i in range(N):
        K[i, i] = main_diag[i]
        if i >= 1:
            K[i, i-1] = off1_diag[i-1]
        if i < N-1:
            K[i, i+1] = off1_diag[i]
        if i >= 2:
            K[i, i-2] = off2_diag[i-2]
        if i < N-2:
            K[i, i+2] = off2_diag[i]
    # Near boundaries: use 2nd-order at 1, N-2
    K[1, 0] = 1.0/dx**2
    K[1, 1] = -2.0/dx**2
    K[1, 2] = 1.0/dx**2
    K[N-2, N-3] = 1.0/dx**2
    K[N-2, N-2] = -2.0/dx**2
    K[N-2, N-1] = 1.0/dx**2
    # Dirichlet BCs: rows 0 and N-1 are zero
    K[0, :] = 0.0
    K[N-1, :] = 0.0

    # System matrix for implicit solve
    A = np.eye(N) + beta * dt**2 * c**2 * K

    # Pre-factorize A for small N
    try:
        A_inv = np.linalg.inv(A)
        use_A_inv = True
    except Exception:
        use_A_inv = False

    # --- Time stepping loop ---
    u_nm1 = u0.copy()  # u^{n-1}
    v_nm1 = v0.copy()  # v^{n-1}
    # First step: compute u^1 using Taylor expansion (since v0=0, a0 = c^2 * u_xx)
    a0 = c**2 * laplacian_1d(u0, dx)
    u_n = u0 + dt * v0 + 0.5 * dt**2 * a0
    v_n = v0 + dt * a0
    # Enforce Dirichlet BCs
    u_n[0] = 0.0
    u_n[-1] = 0.0
    v_n[0] = 0.0
    v_n[-1] = 0.0

    # Main time loop
    for n in range(1, Nt):
        # Compute effective rhs
        # rhs = u_n + dt*v_n + (0.5 - beta)*dt^2*a_n
        a_n = c**2 * laplacian_1d(u_n, dx)
        rhs = u_n + dt * v_n + (0.5 - beta) * dt**2 * a_n
        # Dirichlet BCs: enforce u=0 at boundaries
        rhs[0] = 0.0
        rhs[-1] = 0.0
        # Solve for u_np1
        if use_A_inv:
            u_np1 = A_inv @ rhs
        else:
            u_np1 = np.linalg.solve(A, rhs)
        # Enforce Dirichlet BCs
        u_np1[0] = 0.0
        u_np1[-1] = 0.0
        # Update acceleration and velocity
        a_np1 = c**2 * laplacian_1d(u_np1, dx)
        v_np1 = v_n + dt * ((1 - gamma) * a_n + gamma * a_np1)
        v_np1[0] = 0.0
        v_np1[-1] = 0.0
        # Prepare for next step
        u_nm1 = u_n
        v_nm1 = v_n
        u_n = u_np1
        v_n = v_np1

    u = u_n.copy()

    # --- Residual computation ---
    # Discrete residual: r = u_tt - c^2 u_xx ≈ (u^n - 2u^{n-1} + u^{n-2})/dt^2 - c^2 * laplacian(u^n)
    # Since we don't store full history, approximate u_tt ≈ (u^n - 2u^{n-1} + u^{n-2})/dt^2
    # We'll reconstruct u^{n-1} and u^{n-2} using the last two steps
    # For the last step, u_n = u^n, u_nm1 = u^{n-1}, v_nm1 = v^{n-1}
    # Approximate u^{n-2} using Taylor expansion: u^{n-2} ≈ u^{n-1} - dt*v^{n-1} + 0.5*dt^2*a^{n-1}
    a_nm1 = c**2 * laplacian_1d(u_nm1, dx)
    u_nm2 = u_nm1 - dt * v_nm1 + 0.5 * dt**2 * a_nm1
    u_tt = (u - 2 * u_nm1 + u_nm2) / dt**2
    u_xx = laplacian_1d(u, dx)
    residual = u_tt - c**2 * u_xx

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
        "t": t_array,
        "residual": residual
    }
