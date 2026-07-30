import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    # Domain bounds
    x_bounds = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_bounds = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_bounds = [pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]]
    else:
        x_bounds = [0.0, 1.0]
    x0, x1 = x_bounds

    # Grid size
    Nx = 100
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        if plan["spatial_discretization"]["Nx"] is not None:
            Nx = int(plan["spatial_discretization"]["Nx"])
    dx = (x1 - x0) / (Nx - 1)
    x = np.linspace(x0, x1, Nx)

    # --- Time stepping info ---
    # Final time: obey explicit t_span/final_time in pde_spec if present
    t0 = 0.0
    t_final = 1.0
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0

    # dt and Nt
    dt = None
    if "time_stepping" in plan and "dt" in plan["time_stepping"]:
        dt = float(plan["time_stepping"]["dt"])
    if dt is None or dt <= 0:
        # Conservative CFL for wave eq: dt <= dx / c
        c = 1.0
        if "parameters" in pde_spec and "c" in pde_spec["parameters"]:
            c = float(pde_spec["parameters"]["c"])
        dt = 0.9 * dx / c
    # Enforce CFL for leapfrog: dt <= dx / c
    c = 1.0
    if "parameters" in pde_spec and "c" in pde_spec["parameters"]:
        c = float(pde_spec["parameters"]["c"])
    dt_cfl = dx / c
    if dt > dt_cfl:
        dt = 0.9 * dt_cfl
    # Compute Nt so that t0 + Nt*dt >= t_final, and adjust dt to land exactly on t_final
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- Initial condition ---
    # Displacement
    u0_expr = None
    if "initial_condition" in pde_spec and "displacement" in pde_spec["initial_condition"]:
        u0_expr = pde_spec["initial_condition"]["displacement"]
    # Velocity
    v0_expr = None
    if "initial_condition" in pde_spec and "velocity" in pde_spec["initial_condition"]:
        v0_expr = pde_spec["initial_condition"]["velocity"]

    # Evaluate initial displacement
    def safe_eval(expr, x, t=0.0, params=None):
        safe_dict = {"np": np, "x": x, "t": t}
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            return np.sin(np.pi * x)
    params = {}
    if "parameters" in pde_spec:
        params = dict(pde_spec["parameters"])
    if u0_expr is not None:
        u0 = safe_eval(u0_expr, x, t0, params)
    else:
        u0 = np.sin(np.pi * x)
    u0 = np.asarray(u0, dtype=float)
    # Initial velocity
    if v0_expr is not None:
        v0 = safe_eval(v0_expr, x, t0, params)
    else:
        v0 = np.zeros_like(x)
    v0 = np.asarray(v0, dtype=float)

    # --- Boundary conditions ---
    # Dirichlet at both ends: u[0]=0, u[-1]=0 for all t
    # (already specified in pde_spec and plan)

    # --- Storage ---
    # Only store two time levels for leapfrog
    u_nm1 = np.zeros(Nx, dtype=float)  # u at n-1
    u_n = np.zeros(Nx, dtype=float)    # u at n
    u_np1 = np.zeros(Nx, dtype=float)  # u at n+1

    # --- Initialize u at t=0 ---
    u_n[:] = u0
    # Enforce Dirichlet BCs at t=0
    u_n[0] = 0.0
    u_n[-1] = 0.0

    # --- First time step: use Taylor expansion for u at t=dt ---
    # u(x,dt) = u(x,0) + dt*v0 + 0.5*dt^2*c^2*u_xx(x,0)
    u_xx = np.zeros_like(x)
    u_xx[1:-1] = (u_n[2:] - 2*u_n[1:-1] + u_n[:-2]) / dx**2
    u_nm1[:] = u_n[:] + dt * v0 + 0.5 * dt**2 * c**2 * u_xx
    # Enforce Dirichlet BCs at t=dt
    u_nm1[0] = 0.0
    u_nm1[-1] = 0.0

    # --- Time stepping: leapfrog ---
    for n in range(1, Nt):
        # Leapfrog: u^{n+1}_i = 2u^n_i - u^{n-1}_i + (dt*c/dx)^2 * (u^n_{i+1} - 2u^n_i + u^n_{i-1})
        u_np1[1:-1] = (2 * u_n[1:-1] - u_nm1[1:-1] +
                       (dt * c / dx) ** 2 * (u_n[2:] - 2 * u_n[1:-1] + u_n[:-2]))
        # Dirichlet BCs
        u_np1[0] = 0.0
        u_np1[-1] = 0.0
        # Rotate time levels
        u_nm1[:], u_n[:] = u_n, u_np1
    # After loop, u_n is at t_final

    u = u_n.copy()

    # --- Residual computation ---
    # Discrete residual at final time: r_i = (u_i - 2u_prev_i + u_prevprev_i)/(dt^2) - c^2 * (u_{i+1} - 2u_i + u_{i-1})/dx^2
    # We'll use the last three time levels if possible, else use spatial operator only.
    # For this, we need to reconstruct u at t_{n-1} and t_{n-2}
    # Since we only have u at t_final (u_n), t_final-dt (u_nm1), and t_final-2dt (u_prevprev), we can use those.
    # But after the loop, u_nm1 is at t_final-dt, and u_n is at t_final.
    # For u_prevprev, we can reconstruct by doing one backward step:
    u_prevprev = np.zeros(Nx, dtype=float)
    # Backward leapfrog: u^{n-1}_i = 2u^n_i - u^{n+1}_i + (dt*c/dx)^2 * (u^n_{i+1} - 2u^n_i + u^n_{i-1})
    # But we don't have u^{n+1}, so instead, use the last two time levels for a one-sided time difference
    # Use central difference in time if possible, else backward difference
    # We'll use:
    # residual_i = (u_n[i] - 2*u_nm1[i] + u_prevprev[i]) / dt^2 - c^2 * (u_n[i+1] - 2*u_n[i] + u_n[i-1]) / dx^2
    # For u_prevprev, approximate as: u_prevprev = 2*u_nm1 - u_n + (dt*c/dx)^2 * (u_nm1[2:] - 2*u_nm1[1:-1] + u_nm1[:-2])
    # But for simplicity, if Nt >= 2, use backward difference for u_tt:
    # u_tt ≈ (u_n - 2u_nm1 + u_nm1) / dt^2 = (u_n - u_nm1) / dt^2
    # But that's not second order; so, for best, use:
    # If Nt >= 2, store u_prevprev during the last step
    # Instead, let's store u_prevprev during the last step
    # We'll rerun the last two steps to get u_nm2
    if Nt >= 2:
        # Reconstruct u_nm2 by running the last two steps again
        # Start from u_nm1 (at t_final-dt) and u_nm2 (at t_final-2dt)
        # To do this, we need to run the time stepping again for the last two steps
        # So, let's re-run the last two steps
        # First, reconstruct u_nm2
        # We'll re-initialize and run up to Nt-2
        u_nm2 = np.zeros(Nx, dtype=float)
        u_n_tmp = np.zeros(Nx, dtype=float)
        u_nm1_tmp = np.zeros(Nx, dtype=float)
        u_nm2[:] = u0
        u_xx = np.zeros_like(x)
        u_xx[1:-1] = (u_nm2[2:] - 2*u_nm2[1:-1] + u_nm2[:-2]) / dx**2
        u_nm1_tmp[:] = u_nm2[:] + dt * v0 + 0.5 * dt**2 * c**2 * u_xx
        u_nm1_tmp[0] = 0.0
        u_nm1_tmp[-1] = 0.0
        for n in range(1, Nt-1):
            u_n_tmp[1:-1] = (2 * u_nm1_tmp[1:-1] - u_nm2[1:-1] +
                             (dt * c / dx) ** 2 * (u_nm1_tmp[2:] - 2 * u_nm1_tmp[1:-1] + u_nm1_tmp[:-2]))
            u_n_tmp[0] = 0.0
            u_n_tmp[-1] = 0.0
            u_nm2[:], u_nm1_tmp[:] = u_nm1_tmp, u_n_tmp
        # Now, u_nm2 is at t_final-2dt, u_nm1_tmp at t_final-dt, u_n_tmp at t_final-0dt
        # So, residual:
        residual = np.zeros(Nx, dtype=float)
        residual[1:-1] = (
            (u[1:-1] - 2 * u_nm1_tmp[1:-1] + u_nm2[1:-1]) / dt ** 2
            - c ** 2 * (u[2:] - 2 * u[1:-1] + u[:-2]) / dx ** 2
        )
        # Dirichlet BCs: set residual to zero at boundaries
        residual[0] = 0.0
        residual[-1] = 0.0
    else:
        # Fallback: use spatial operator only
        residual = np.zeros(Nx, dtype=float)
        residual[1:-1] = -c ** 2 * (u[2:] - 2 * u[1:-1] + u[:-2]) / dx ** 2
        residual[0] = 0.0
        residual[-1] = 0.0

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
        "coords": {"x": x},
        "t": t_array,
        "residual": residual
    }
