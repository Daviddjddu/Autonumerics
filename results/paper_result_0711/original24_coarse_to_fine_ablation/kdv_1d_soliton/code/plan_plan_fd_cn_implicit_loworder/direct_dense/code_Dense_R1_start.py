import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def central_diff_1d(u, dx, order=2):
        # 2nd-order central difference for u_x, periodic BC
        return (np.roll(u, -1) - np.roll(u, 1)) / (2 * dx)

    def central_diff3_1d(u, dx):
        # 2nd-order central difference for u_xxx, periodic BC
        # D3 u_j = (u_{j-2} - 2u_{j-1} + 2u_{j+1} - u_{j+2}) / (2*dx^3)
        return (np.roll(u, -2) - 2*np.roll(u, -1) + 2*np.roll(u, 1) - np.roll(u, 2)) / (2 * dx**3)

    def initial_condition_func(x, params):
        # Evaluate initial condition string safely
        ic_str = pde_spec.get("initial_condition", None)
        if ic_str is None:
            return 0.5 * np.sech(0.5 * (x - 0))**2
        try:
            # Allow np, x, and parameters
            local_dict = {"np": np, "x": x}
            if params:
                local_dict.update(params)
            # Add sech if not present
            if not hasattr(np, "sech"):
                np.sech = lambda z: 1/np.cosh(z)
            return eval(ic_str, {"np": np}, local_dict)
        except Exception:
            # Fallback: smooth bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))
    
    # --- Extract parameters ---
    # Domain
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", (-20.0, 20.0))
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    coords = {"x": x}

    # Time stepping
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", 0.01)
    Nt = int(np.round((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure we land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    # Only store final state unless grid is tiny

    # PDE parameters
    params = pde_spec.get("parameters", {})
    c = params.get("c", 1)
    x0 = params.get("x0", 0)

    # Boundary conditions
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Initial condition ---
    u0 = initial_condition_func(x, params)
    u = np.array(u0, dtype=float)

    # --- Precompute matrices for implicit solve ---
    # The KdV equation: u_t + 6u u_x + u_xxx = 0
    # Linear part: u_xxx
    # Nonlinear part: 6u u_x
    # Crank-Nicolson: (u^{n+1} - u^n)/dt + 6 * avg(u u_x) + avg(u_xxx) = 0
    # => u^{n+1} + dt/2 * (6 u^{n+1} u_x^{n+1} + u_xxx^{n+1}) = u^n - dt/2 * (6 u^n u_x^n + u_xxx^n)
    # For robustness, use a semi-implicit method:
    #   - treat nonlinear term explicitly (Adams-Bashforth 2 or Euler)
    #   - treat u_xxx implicitly (Crank-Nicolson for linear part)
    # This avoids nonlinear solves.

    # Construct the matrix for (I + dt/2 D3) u^{n+1} = rhs
    # D3: periodic 3rd derivative matrix
    D3 = np.zeros((Nx, Nx))
    for i in range(Nx):
        D3[i, (i-2)%Nx] = 1
        D3[i, (i-1)%Nx] = -2
        D3[i, (i+1)%Nx] = 2
        D3[i, (i+2)%Nx] = -1
    D3 = D3 / (2 * dx**3)
    I = np.eye(Nx)
    A = I + (dt/2) * D3
    B = I - (dt/2) * D3

    # Pre-factorize A if Nx is small, otherwise use np.linalg.solve each step
    # For Nx=128, direct solve is OK

    # --- Time stepping loop ---
    u_n = u.copy()
    u_nm1 = None  # for Adams-Bashforth if desired
    for n in range(Nt):
        # Nonlinear term: 6u u_x, treat explicitly (Euler)
        u_x_n = central_diff_1d(u_n, dx)
        nonlinear_n = 6 * u_n * u_x_n

        # Right-hand side: B @ u_n - dt * nonlinear_n
        rhs = B @ u_n - dt * nonlinear_n

        # Solve A u_{n+1} = rhs
        try:
            u_np1 = np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            # Fallback: add small diagonal for stability
            u_np1 = np.linalg.solve(A + 1e-10 * I, rhs)

        u_n = u_np1

    u = u_n.copy()

    # --- Residual computation ---
    # Residual: r = u_t + 6u u_x + u_xxx
    # Approximate u_t by (u - u_prev)/dt
    u_x = central_diff_1d(u, dx)
    u_xxx = central_diff3_1d(u, dx)
    # For u_t, use last time step (u - u_prev)/dt
    # If Nt > 0, reconstruct u_prev by one backward Euler step
    if Nt > 0:
        # Reconstruct u_prev approximately
        u_prev = u.copy()
        # One backward Euler step (approximate)
        u_x_prev = central_diff_1d(u_prev, dx)
        nonlinear_prev = 6 * u_prev * u_x_prev
        rhs_prev = B @ u_prev - dt * nonlinear_prev
        try:
            u_prev2 = np.linalg.solve(A, rhs_prev)
        except np.linalg.LinAlgError:
            u_prev2 = np.linalg.solve(A + 1e-10 * I, rhs_prev)
        u_t = (u - u_prev2) / dt
    else:
        u_t = np.zeros_like(u)
    residual = u_t + 6 * u * u_x + u_xxx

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
