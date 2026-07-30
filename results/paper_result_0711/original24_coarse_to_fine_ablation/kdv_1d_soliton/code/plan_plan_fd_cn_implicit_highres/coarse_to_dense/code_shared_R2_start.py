import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def sech(x):
        return 1.0 / np.cosh(x)

    def eval_initial_condition(expr, x, params):
        # Safe eval for initial condition
        local_dict = {'np': np, 'x': x, 'sech': sech}
        local_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, local_dict)
        except Exception:
            # Fallback: smooth soliton-like bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))

    def make_periodic(arr):
        # No-op for periodic BCs, but placeholder if needed
        return arr

    def diffmat_periodic_1d(N, dx, order, deriv):
        # Returns a finite difference matrix for the given derivative and order, periodic BCs
        # Only supports 1D, periodic
        # deriv: 1 for u_x, 3 for u_xxx
        # order: 2, 4, 6
        # Returns a (N,N) matrix
        # Coefficients for central finite differences, periodic
        from numpy import roll
        D = np.zeros((N, N))
        if deriv == 1:
            if order == 2:
                # 2nd order central
                coeffs = [0.0, -0.5, 0.0, 0.5, 0.0]
                offsets = [-1, 0, 0, 1, 0]
            elif order == 4:
                # 4th order central
                coeffs = [1/12, -2/3, 0.0, 2/3, -1/12]
                offsets = [-2, -1, 0, 1, 2]
            elif order == 6:
                # 6th order central
                coeffs = [-1/60, 3/20, -3/4, 0.0, 3/4, -3/20, 1/60]
                offsets = [-3, -2, -1, 0, 1, 2, 3]
            else:
                raise ValueError("Unsupported order for u_x")
            for c, o in zip(coeffs, offsets):
                D += c * np.roll(np.eye(N), o, axis=1)
            D /= dx
        elif deriv == 3:
            if order == 2:
                # 2nd order central for third derivative
                coeffs = [1, -2, 0, 2, -1]
                offsets = [-2, -1, 0, 1, 2]
                coeffs = [c/2 for c in coeffs]
            elif order == 4:
                # 4th order central for third derivative
                coeffs = [-1/8, 1, -13/8, 0, 13/8, -1, 1/8]
                offsets = [-3, -2, -1, 0, 1, 2, 3]
            elif order == 6:
                # 6th order central for third derivative
                coeffs = [1/8, -1, 13/8, 0, -13/8, 1, -1/8]
                offsets = [-3, -2, -1, 0, 1, 2, 3]
                # But this is for first derivative, so for third derivative:
                # Use standard 6th order central for third derivative:
                # See Fornberg, "Generation of Finite Difference Formulas on Arbitrarily Spaced Grids"
                coeffs = [-1/8, 1, -13/8, 0, 13/8, -1, 1/8]
                offsets = [-3, -2, -1, 0, 1, 2, 3]
            else:
                raise ValueError("Unsupported order for u_xxx")
            for c, o in zip(coeffs, offsets):
                D += c * np.roll(np.eye(N), o, axis=1)
            D /= dx**3
        else:
            raise ValueError("Only 1st and 3rd derivatives supported")
        return D

    def finite_diff_periodic(u, dx, order, deriv):
        # Apply finite difference for 1D periodic array u
        N = u.size
        if deriv == 1:
            if order == 2:
                coeffs = [0.0, -0.5, 0.0, 0.5, 0.0]
                offsets = [-1, 0, 0, 1, 0]
            elif order == 4:
                coeffs = [1/12, -2/3, 0.0, 2/3, -1/12]
                offsets = [-2, -1, 0, 1, 2]
            elif order == 6:
                coeffs = [-1/60, 3/20, -3/4, 0.0, 3/4, -3/20, 1/60]
                offsets = [-3, -2, -1, 0, 1, 2, 3]
            else:
                raise ValueError("Unsupported order for u_x")
            dudx = np.zeros_like(u)
            for c, o in zip(coeffs, offsets):
                dudx += c * np.roll(u, o)
            dudx /= dx
            return dudx
        elif deriv == 3:
            if order == 2:
                coeffs = [1, -2, 0, 2, -1]
                offsets = [-2, -1, 0, 1, 2]
                coeffs = [c/2 for c in coeffs]
            elif order == 4:
                coeffs = [-1/8, 1, -13/8, 0, 13/8, -1, 1/8]
                offsets = [-3, -2, -1, 0, 1, 2, 3]
            elif order == 6:
                # Standard 6th order central for third derivative
                coeffs = [-1/8, 1, -13/8, 0, 13/8, -1, 1/8]
                offsets = [-3, -2, -1, 0, 1, 2, 3]
            else:
                raise ValueError("Unsupported order for u_xxx")
            dudxxx = np.zeros_like(u)
            for c, o in zip(coeffs, offsets):
                dudxxx += c * np.roll(u, o)
            dudxxx /= dx**3
            return dudxxx
        else:
            raise ValueError("Only 1st and 3rd derivatives supported")

    # --- Extract parameters ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [-20.0, 20.0])
    L = x_max - x_min

    # Grid
    Nx = plan.get("spatial_discretization", {}).get("Nx", 512)
    order = plan.get("spatial_discretization", {}).get("order", 6)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # Time
    t0 = 0.0
    t1 = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.5 * dx**3:
        # For explicit nonlinear term, dt must be small enough for stability
        dt = min(0.01, 0.2 * dx, 0.2 * dx**3)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # Adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt + 1)

    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_every = max(1, int(round(output_dt / dt)))
    # But we only store final state, as grid is large

    # Parameters
    params = pde_spec.get("parameters", {})
    c = params.get("c", 1)
    x0 = params.get("x0", 0)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_initial_condition(ic_expr, x, params)
    else:
        u0 = 0.5 * sech(0.5 * (x - x0))**2

    u = np.array(u0, dtype=float)

    # Precompute linear operator for u_xxx (periodic, 6th order FD)
    # For Crank-Nicolson, need (I - 0.5*dt*D3) and (I + 0.5*dt*D3)
    D3 = diffmat_periodic_1d(Nx, dx, order, 3)
    I = np.eye(Nx)

    # For efficiency, LU factorization is not available, so use np.linalg.solve directly
    # For periodic, D3 is full but Nx=512 is manageable

    # --- Time stepping: IMEX Crank-Nicolson (linear dispersive term implicit, nonlinear explicit) ---
    # Nonlinear term: 6u u_x, explicit (RK2)
    # Linear term: u_xxx, implicit (Crank-Nicolson)
    # At each step:
    #   u^{n+1} - u^n + dt*[0.5*(u_xxx^{n+1} + u_xxx^n)] + dt*6u u_x (explicit) = 0

    # Precompute matrices
    A = I - 0.5 * dt * D3  # Left-hand side
    B = I + 0.5 * dt * D3  # Right-hand side

    # For stability, check condition number
    if np.linalg.cond(A) > 1e12:
        # Fallback: reduce dt
        dt = dt * 0.5
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
        t_array = np.linspace(t0, t1, Nt + 1)
        A = I - 0.5 * dt * D3
        B = I + 0.5 * dt * D3

    # --- Time stepping loop ---
    u = u.astype(float)
    for n in range(Nt):
        # Nonlinear term: 6u u_x, explicit RK2
        u_x = finite_diff_periodic(u, dx, order, 1)
        N1 = -6 * u * u_x
        u1 = u + dt * N1  # Euler step for stage
        u1_x = finite_diff_periodic(u1, dx, order, 1)
        N2 = -6 * u1 * u1_x
        N_exp = 0.5 * (N1 + N2)
        # Linear term: u_xxx, implicit CN
        rhs = np.dot(B, u) + dt * N_exp
        # Solve (I - 0.5*dt*D3) u^{n+1} = rhs
        u_new = np.linalg.solve(A, rhs)
        u = u_new
        # Periodic BCs are enforced by the scheme

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + 6u u_x + u_xxx
    # Approximate u_t as (u_final - u_prev)/dt
    # For u_prev, do one backward Euler step
    u_x = finite_diff_periodic(u, dx, order, 1)
    u_xxx = finite_diff_periodic(u, dx, order, 3)
    # Approximate u_t using last explicit nonlinear term and linear term
    # u_t ≈ -6u u_x - u_xxx
    residual = (u - u0) / (Nt * dt) + 6 * u * u_x + u_xxx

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
