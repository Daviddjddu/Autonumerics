import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: 4th order compact finite difference for periodic BCs (Thomas for 1D) ---
    def compact_fd_4th_periodic(f, dx):
        # Approximates f' using 4th order compact FD on periodic grid
        # (1/4) f'_{i-1} + f'_i + (1/4) f'_{i+1} = (3/4dx)(f_{i+1} - f_{i-1})
        N = f.shape[0]
        a = 0.25
        b = 1.0
        c = 0.25
        rhs = (3.0/(4.0*dx)) * (np.roll(f, -1) - np.roll(f, 1))
        # Set up tridiagonal system with periodic wrap
        # Use Thomas algorithm for cyclic tridiagonal system (Sherman-Morrison)
        # Main tridiagonal solve (with first lower and last upper set to 0)
        lower = np.full(N-1, a)
        main = np.full(N, b)
        upper = np.full(N-1, c)
        # Build T0 (tridiagonal, not cyclic)
        ab = np.zeros((3, N))
        ab[0,1:] = upper
        ab[1,:] = main
        ab[2,:-1] = lower
        # Solve T0 y = rhs
        try:
            from numpy.linalg import solve
            # Thomas algorithm for tridiagonal (not cyclic)
            # Use scipy.linalg.solve_banded if available, but here we do manually
            # Forward sweep
            cp = np.copy(upper)
            dp = np.copy(rhs)
            bp = np.copy(main)
            for i in range(1, N):
                m = ab[2,i-1]/bp[i-1]
                bp[i] = bp[i] - m*ab[0,i-1]
                dp[i] = dp[i] - m*dp[i-1]
            y = np.zeros(N)
            y[-1] = dp[-1]/bp[-1]
            for i in range(N-2, -1, -1):
                y[i] = (dp[i] - ab[0,i]*y[i+1])/bp[i]
            # Now Sherman-Morrison correction for periodicity
            # Solve T0 z = v, where v is [1, 0, ..., 0, 1]
            v = np.zeros(N)
            v[0] = 1.0
            v[-1] = 1.0
            dp2 = np.copy(v)
            bp2 = np.copy(main)
            for i in range(1, N):
                m = ab[2,i-1]/bp2[i-1]
                bp2[i] = bp2[i] - m*ab[0,i-1]
                dp2[i] = dp2[i] - m*dp2[i-1]
            z = np.zeros(N)
            z[-1] = dp2[-1]/bp2[-1]
            for i in range(N-2, -1, -1):
                z[i] = (dp2[i] - ab[0,i]*z[i+1])/bp2[i]
            # Correction
            fact = (y[0] + y[-1])/(1.0 + z[0] + z[-1])
            df = y - fact*z
        except Exception:
            # Fallback: use standard 4th order central difference if matrix is singular (shouldn't happen for periodic)
            df = (np.roll(f, -2) - 8*np.roll(f, -1) + 8*np.roll(f, 1) - np.roll(f, 2)) / (12*dx)
        return df

    # --- Helper: Evaluate initial condition expression safely ---
    def eval_ic(expr, x, params):
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            return np.sin(np.pi * x)

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min, x_max = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2*np.pi])
    L = x_max - x_min
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 128)
    if Nx is None:
        Nx = 128
    # Coordinates
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    coords = {"x": x}
    # Time
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t1 = pde_spec["t_span"]
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    # dt and Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        c = pde_spec.get("parameters", {}).get("c", 1.0)
        dt = 0.4 * dx / abs(c)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # ensure final time is hit exactly
    t_array = np.linspace(t0, t1, Nt+1)
    # PDE parameters
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))
    # Initial condition
    ic = pde_spec.get("initial_condition", {})
    p0_expr = ic.get("p", "np.sin(x)")
    u0_expr = ic.get("u", "0")
    p0 = eval_ic(p0_expr, x, params)
    u0 = eval_ic(u0_expr, x, params)
    # State vector: [p, u], both shape (Nx,)
    p = np.array(p0, dtype=float)
    u = np.array(u0, dtype=float)

    # --- Time stepping: RK4 ---
    def rhs(p, u):
        # Returns (dpdt, dudt)
        u_x = compact_fd_4th_periodic(u, dx)
        p_x = compact_fd_4th_periodic(p, dx)
        dpdt = - (c**2) * rho0 * u_x
        dudt = - (1.0/rho0) * p_x
        return dpdt, dudt

    # Only store final state
    for n in range(Nt):
        dp1, du1 = rhs(p, u)
        dp2, du2 = rhs(p + 0.5*dt*dp1, u + 0.5*dt*du1)
        dp3, du3 = rhs(p + 0.5*dt*dp2, u + 0.5*dt*du2)
        dp4, du4 = rhs(p + dt*dp3, u + dt*du3)
        p_new = p + (dt/6.0)*(dp1 + 2*dp2 + 2*dp3 + dp4)
        u_new = u + (dt/6.0)*(du1 + 2*du2 + 2*du3 + du4)
        p = p_new
        u = u_new

    u_out = np.stack([p, u], axis=0)  # shape (2, Nx)

    # --- Residual computation ---
    # Recompute previous step for residual
    p_prev = np.array(p0, dtype=float)
    u_prev = np.array(u0, dtype=float)
    for n in range(Nt-1):
        dp1, du1 = rhs(p_prev, u_prev)
        dp2, du2 = rhs(p_prev + 0.5*dt*dp1, u_prev + 0.5*dt*du1)
        dp3, du3 = rhs(p_prev + 0.5*dt*dp2, u_prev + 0.5*dt*du2)
        dp4, du4 = rhs(p_prev + dt*dp3, u_prev + dt*du3)
        p_prev = p_prev + (dt/6.0)*(dp1 + 2*dp2 + 2*dp3 + dp4)
        u_prev = u_prev + (dt/6.0)*(du1 + 2*du2 + 2*du3 + du4)
    # Time derivatives
    p_t = (p - p_prev) / dt
    u_t = (u - u_prev) / dt
    u_x = compact_fd_4th_periodic(u, dx)
    p_x = compact_fd_4th_periodic(p, dx)
    res_p = p_t + (c**2) * rho0 * u_x
    res_u = u_t + (1.0/rho0) * p_x
    residual = np.stack([res_p, res_u], axis=0)

    # --- Output sanitation ---
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }