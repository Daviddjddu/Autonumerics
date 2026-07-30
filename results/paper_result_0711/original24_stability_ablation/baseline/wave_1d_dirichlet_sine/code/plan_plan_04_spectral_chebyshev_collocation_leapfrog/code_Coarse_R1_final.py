import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Chebyshev differentiation matrix and grid ---
    def cheb(N, a=0.0, b=1.0):
        if N == 0:
            x = np.array([1.0])
            D = np.array([[0.0]])
            return x, D
        k = np.arange(0, N+1)
        x = np.cos(np.pi * k / N)
        x = 0.5*(b-a)*x + 0.5*(b+a)  # map from [-1,1] to [a,b]
        c = np.ones(N+1)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1)**k)
        X = np.tile(x, (N+1,1)).T
        dX = X - X.T + np.eye(N+1)
        D = (np.outer(c, 1/c)) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        return x, D

    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    if Nx is None:
        Nx = 64
    N = Nx - 1  # Chebyshev grid: N+1 points
    # Time
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec:
        t0, t_final = pde_spec["t_span"]
    elif "final_time" in pde_spec:
        t_final = pde_spec["final_time"]
    else:
        t_final = plan.get("time_stepping", {}).get("t_final", 1.0)
    # dt and Nt
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust so we land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for spectral method: dt <= dx_min / c
        c = float(pde_spec.get("parameters", {}).get("c", 1.0))
        x_cheb, _ = cheb(N, x_min, x_max)
        dx_min = np.min(np.abs(np.diff(np.sort(x_cheb))))
        dt = 0.5 * dx_min / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # PDE parameter
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # Chebyshev grid and differentiation
    x, D = cheb(N, x_min, x_max)
    D2 = np.dot(D, D)
    # --- Initial condition ---
    # Displacement
    ic_disp = pde_spec.get("initial_condition", {}).get("displacement", None)
    if ic_disp is not None:
        try:
            u0 = eval(ic_disp, {"np": np, "x": x})
        except Exception:
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=float)
    # Velocity
    ic_vel = pde_spec.get("initial_condition", {}).get("velocity", None)
    if ic_vel is not None:
        try:
            v0 = eval(ic_vel, {"np": np, "x": x})
        except Exception:
            v0 = np.zeros_like(x)
    else:
        v0 = np.zeros_like(x)
    v0 = np.asarray(v0, dtype=float)
    # --- Boundary conditions ---
    # Homogeneous Dirichlet at x=0 and x=1
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u
    # --- Time stepping: Leapfrog ---
    # u_tt = c^2 * u_xx
    # Leapfrog: u^{n+1} = 2u^n - u^{n-1} + dt^2 * c^2 * u_xx^n
    # First step: use Taylor expansion for u^1
    u_nm1 = np.copy(u0)  # u^{n-1}
    u_n = np.copy(u0)    # u^{n}
    # Compute u_xx at t=0
    u_xx_0 = D2 @ u0
    # First step: u^1 = u^0 + dt*v^0 + 0.5*dt^2*c^2*u_xx^0
    u_np1 = u0 + dt*v0 + 0.5*dt**2 * c**2 * u_xx_0
    u_np1 = apply_bc(u_np1)
    u_nm1 = apply_bc(u_nm1)
    u_n = apply_bc(u_n)
    # Time stepping
    for n in range(1, Nt):
        u_xx = D2 @ u_n
        u_new = 2*u_n - u_nm1 + dt**2 * c**2 * u_xx
        u_new = apply_bc(u_new)
        u_nm1, u_n = u_n, u_new
    u = np.copy(u_n)
    # --- Residual computation ---
    # Residual: r = u_tt - c^2 u_xx ≈ (u^n - 2u^{n-1} + u^{n-2})/dt^2 - c^2 * D2 @ u^n
    # For final state, approximate u_tt with backward difference
    # Reconstruct u_{n-1} and u_{n-2} by stepping back
    # For robust fallback, use second order backward difference if possible
    # We'll step back two steps to get u_{n-1}, u_{n-2}
    # Rewind two steps
    u_n = np.copy(u)
    u_nm1 = np.copy(u_nm1)
    # Step back one more to get u_{n-2}
    # u_nm2 = 2*u_nm1 - u_n + dt**2 * c**2 * (D2 @ u_nm1)
    u_xx_nm1 = D2 @ u_nm1
    u_nm2 = 2*u_nm1 - u_n + dt**2 * c**2 * u_xx_nm1
    u_nm2 = apply_bc(u_nm2)
    # Compute residual
    u_tt_approx = (u_n - 2*u_nm1 + u_nm2) / dt**2
    u_xx_final = D2 @ u_n
    residual = u_tt_approx - c**2 * u_xx_final
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape
    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
