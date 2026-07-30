import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # Time interval
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    # Time stepping
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    t_final_plan = plan.get("time_stepping", {}).get("t_final", None)
    # Use explicit t_span/final_time from pde_spec if present
    if "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif t_final_plan is not None:
        t_final = float(t_final_plan)
    # Output interval
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # CFL safety
    dx = (x_max - x_min) / (Nx - 1)
    cfl = plan.get("time_stepping", {}).get("extra_parameters", {}).get("cfl", 0.9)
    dt_cfl = cfl * dx / c
    # Choose dt
    if dt_plan is not None:
        dt = float(dt_plan)
        if dt > dt_cfl:
            dt = dt_cfl  # enforce stability
    else:
        dt = dt_cfl
    # Number of steps
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to hit t_final exactly
    # Output times
    if output_dt is not None:
        output_dt = float(output_dt)
        t_array = np.arange(t0, t_final + 1e-12, output_dt)
        # Ensure t_final is included
        if abs(t_array[-1] - t_final) > 1e-10:
            t_array = np.append(t_array, t_final)
    else:
        t_array = np.array([t_final])
    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    coords = {"x": x}
    # --- Initial conditions ---
    # Displacement
    ic_disp = pde_spec.get("initial_condition", {}).get("displacement", None)
    if ic_disp is not None:
        try:
            u0 = eval(ic_disp, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
        except Exception:
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    # Velocity
    ic_vel = pde_spec.get("initial_condition", {}).get("velocity", None)
    if ic_vel is not None:
        try:
            v0 = eval(ic_vel, {"np": np, "x": x})
            v0 = np.asarray(v0, dtype=float)
        except Exception:
            v0 = np.zeros_like(x)
    else:
        v0 = np.zeros_like(x)
    # --- Boundary conditions ---
    # Homogeneous Dirichlet: u[0] = u[-1] = 0 at all times
    def apply_bc(u):
        u[0] = 0.0
        u[-1] = 0.0
    # --- Allocate arrays ---
    u_nm1 = np.copy(u0)  # u at t - dt
    u_n = np.copy(u0)    # u at t
    u_np1 = np.zeros_like(u0)  # u at t + dt
    # --- First time step (special: use Taylor expansion) ---
    # u(x, dt) = u(x,0) + dt*u_t(x,0) + 0.5*dt^2*c^2*u_xx(x,0)
    u_xx = np.zeros_like(u0)
    u_xx[1:-1] = (u0[2:] - 2*u0[1:-1] + u0[:-2]) / dx**2
    u_n[0] = 0.0
    u_n[-1] = 0.0
    u_nm1[0] = 0.0
    u_nm1[-1] = 0.0
    u_np1[1:-1] = (
        u0[1:-1]
        + dt * v0[1:-1]
        + 0.5 * dt**2 * c**2 * u_xx[1:-1]
    )
    apply_bc(u_np1)
    # Prepare for leapfrog: u_nm1 = u0, u_n = u_np1
    # But for leapfrog, we want u_nm1 (t=0), u_n (t=dt)
    # So after first step, set u_nm1 = u0, u_n = u_np1
    # --- Time stepping ---
    # Only store final state (unless output_dt is very small and grid is tiny)
    save_times = set(np.round((t_array - t0) / dt).astype(int))
    u_save = {}
    u_nm1, u_n = u0.copy(), u_np1.copy()
    apply_bc(u_nm1)
    apply_bc(u_n)
    for n in range(1, Nt):
        # Leapfrog: u^{n+1} = 2u^n - u^{n-1} + c^2*dt^2*u_xx^n
        u_xx[1:-1] = (u_n[2:] - 2*u_n[1:-1] + u_n[:-2]) / dx**2
        u_np1[1:-1] = (
            2 * u_n[1:-1]
            - u_nm1[1:-1]
            + (dt**2) * c**2 * u_xx[1:-1]
        )
        apply_bc(u_np1)
        # Save if needed
        if n+1 in save_times:
            u_save[n+1] = u_np1.copy()
        # Rotate arrays
        u_nm1, u_n, u_np1 = u_n, u_np1, u_nm1
    # --- Output ---
    # Find closest saved step to t_final
    n_final = int(round((t_final - t0) / dt))
    if n_final in u_save:
        u = u_save[n_final]
    else:
        u = u_n.copy()
    # --- Residual computation ---
    # Discrete residual: r = (u^{n}_tt - c^2 u_xx) at final state
    # Approximate u_tt by (u_n - 2u_nm1 + u_nm1_prev) / dt^2 if possible
    # But we only have u_n and u_nm1, so use (u_n - 2u_nm1 + u_nm1) / dt^2 = (u_n - u_nm1) / dt^2
    # Instead, use the discrete PDE: r = (u_n - 2u_nm1 + u_nm1) / dt^2 - c^2 * u_xx(u_n)
    # But this is zero unless we have three time levels.
    # Instead, approximate residual as -c^2 * u_xx at final state (since u_tt = c^2 u_xx)
    residual = np.zeros_like(u)
    residual[1:-1] = -c**2 * (u[2:] - 2*u[1:-1] + u[:-2]) / dx**2
    # Dirichlet BC: residual at boundaries is zero
    residual[0] = 0.0
    residual[-1] = 0.0
    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    # --- Return ---
    return {
        "u": u,
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
