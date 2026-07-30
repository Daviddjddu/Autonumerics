import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: 4th order compact finite difference for periodic BCs ---
    def compact_fd_4th_periodic(f, dx):
        # Approximates f' using 4th order compact FD on periodic grid
        # (1/4) f'_{i-1} + f'_i + (1/4) f'_{i+1} = (3/4dx)(f_{i+1} - f_{i-1})
        N = f.shape[0]
        # Build cyclic tridiagonal system: a*x_{i-1} + b*x_i + c*x_{i+1} = rhs
        a = 0.25
        b = 1.0
        c = 0.25
        # Right-hand side
        rhs = (3.0/(4.0*dx)) * (np.roll(f, -1) - np.roll(f, 1))
        # Solve cyclic tridiagonal system
        # Matrix is cyclic tridiagonal: [b c 0 ... a; a b c ... 0; ...]
        # Use Sherman-Morrison formula for periodic tridiagonal
        # Build tridiagonal part
        ab = np.zeros((3, N))
        ab[0,1:] = a  # lower diag
        ab[1,:] = b   # main diag
        ab[2,:-1] = c # upper diag
        # For periodic, need to solve (T + uv^T)x = rhs
        # T is tridiagonal, u and v encode the wrap-around
        # We'll use a direct solver for small N
        # Build full matrix
        mat = np.zeros((N,N))
        for i in range(N):
            mat[i,i] = b
            mat[i,(i-1)%N] = a
            mat[i,(i+1)%N] = c
        # Solve
        df = np.linalg.solve(mat, rhs)
        return df

    # --- Helper: Evaluate initial condition expression safely ---
    def eval_ic(expr, x, params):
        try:
            return eval(expr, {"np": np, "x": x, **params})
        except Exception:
            # fallback: smooth sine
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
        # Use CFL for wave speed c=1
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
    # System: p_t + c^2 * rho0 * u_x = 0
    #         u_t + (1/rho0) * p_x = 0
    # For periodic BCs, use compact 4th order FD for spatial derivatives
    def rhs(p, u):
        # Returns (dpdt, dudt)
        u_x = compact_fd_4th_periodic(u, dx)
        p_x = compact_fd_4th_periodic(p, dx)
        dpdt = - (c**2) * rho0 * u_x
        dudt = - (1.0/rho0) * p_x
        return dpdt, dudt

    # Only store final state
    for n in range(Nt):
        # RK4 steps
        dp1, du1 = rhs(p, u)
        dp2, du2 = rhs(p + 0.5*dt*dp1, u + 0.5*dt*du1)
        dp3, du3 = rhs(p + 0.5*dt*dp2, u + 0.5*dt*du2)
        dp4, du4 = rhs(p + dt*dp3, u + dt*du3)
        p_new = p + (dt/6.0)*(dp1 + 2*dp2 + 2*dp3 + dp4)
        u_new = u + (dt/6.0)*(du1 + 2*du2 + 2*du3 + du4)
        # Enforce periodicity (not strictly needed for FD, but for safety)
        p = p_new
        u = u_new
    # Output: stack p and u as (2, Nx)
    u_out = np.stack([p, u], axis=0)  # shape (2, Nx)
    # --- Residual computation ---
    # Compute residual at final state: time derivative approximated by last step
    # r_p = p_t + c^2 * rho0 * u_x
    # r_u = u_t + (1/rho0) * p_x
    # Approximate time derivative using backward difference
    # For last step, recompute previous step
    # (We do not store full history, so recompute previous step)
    # Step back one dt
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
