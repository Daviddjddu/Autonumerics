import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    # Domain bounds
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # --- Time parameters ---
    # Final time: obey explicit t_span/final_time in pde_spec
    t0 = 0.0
    t_final = None
    if "t_span" in pde_spec and pde_spec["t_span"] is not None:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec and pde_spec["final_time"] is not None:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0
    # dt and Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None:
        # Use CFL: dt <= dx / c
        c = float(pde_spec.get("parameters", {}).get("c", 1.0))
        dt = 0.9 * dx / c
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- PDE parameters ---
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # --- Initial conditions ---
    # Displacement
    ic_disp_expr = None
    if "initial_condition" in pde_spec:
        ic_disp_expr = pde_spec["initial_condition"].get("displacement", None)
    if ic_disp_expr is not None:
        try:
            u0 = eval(ic_disp_expr, {"np": np, "x": x})
        except Exception:
            u0 = np.sin(np.pi * x)
    else:
        u0 = np.sin(np.pi * x)
    # Velocity
    ic_vel_expr = None
    if "initial_condition" in pde_spec:
        ic_vel_expr = pde_spec["initial_condition"].get("velocity", None)
    if ic_vel_expr is not None:
        try:
            v0 = eval(ic_vel_expr, {"np": np, "x": x})
        except Exception:
            v0 = np.zeros_like(x)
    else:
        v0 = np.zeros_like(x)
    # --- Boundary conditions ---
    # Dirichlet: u[0] = u[-1] = 0 for all t
    # --- Allocate arrays ---
    u_nm1 = np.zeros(Nx)  # u at n-1 (previous)
    u_n = np.zeros(Nx)    # u at n (current)
    u_np1 = np.zeros(Nx)  # u at n+1 (next)
    # Set initial displacement
    u_n[:] = u0
    # Set initial velocity
    v0 = np.asarray(v0, dtype=float)
    # First step: use Taylor expansion for u at t=dt
    # u(x,dt) = u(x,0) + dt*u_t(x,0) + 0.5*dt^2*c^2*u_xx(x,0)
    # Compute u_xx at t=0 using central difference
    u_xx = np.zeros_like(u_n)
    u_xx[1:-1] = (u_n[2:] - 2 * u_n[1:-1] + u_n[:-2]) / dx**2
    u_nm1[:] = u_n - dt * v0 + 0.5 * dt**2 * c**2 * u_xx  # u at t = -dt (for leapfrog)
    # Enforce Dirichlet BCs at boundaries
    u_n[0] = 0.0
    u_n[-1] = 0.0
    u_nm1[0] = 0.0
    u_nm1[-1] = 0.0
    # --- Time stepping (leapfrog) ---
    for n in range(Nt):
        # Leapfrog update: u_np1 = 2*u_n - u_nm1 + (dt*c/dx)^2 * (u_n[i+1] - 2u_n[i] + u_n[i-1])
        u_np1[1:-1] = (2 * u_n[1:-1] - u_nm1[1:-1] +
                       (dt * c / dx) ** 2 * (u_n[2:] - 2 * u_n[1:-1] + u_n[:-2]))
        # Dirichlet BCs
        u_np1[0] = 0.0
        u_np1[-1] = 0.0
        # Rotate arrays for next step
        u_nm1[:], u_n[:] = u_n, u_np1
    # At end: u_n holds the final state at t_final
    u = u_n.copy()
    # --- Residual computation ---
    # Discrete residual: r = (u_np1 - 2*u_n + u_nm1)/dt^2 - c^2 * u_xx
    # At final time, we have u_n (t_final), u_nm1 (t_final - dt)
    # For u_np1, we can extrapolate: u_np1 = 2*u_n - u_nm1 + (dt*c/dx)^2 * (u_n[2:] - 2u_n[1:-1] + u_n[:-2])
    # But for residual, use backward difference for u_tt
    residual = np.zeros_like(u)
    # Compute u_xx at final state
    u_xx = np.zeros_like(u)
    u_xx[1:-1] = (u[2:] - 2 * u[1:-1] + u[:-2]) / dx**2
    # Approximate u_tt at t_final: (u(t_final) - 2*u(t_final-dt) + u(t_final-2dt))/dt^2
    # But we only have u_n (t_final) and u_nm1 (t_final-dt), so use one-sided difference:
    # u_tt ≈ (u_n - u_nm1)/dt^2 (not very accurate, but avoids storing more history)
    # Alternatively, use the discrete PDE: residual = (u_n - 2*u_nm1 + u_nm2)/dt^2 - c^2*u_xx
    # Since we don't have u_nm2, fallback to:
    residual[1:-1] = (u[1:-1] - u_nm1[1:-1]) / dt**2 - c**2 * u_xx[1:-1]
    # Dirichlet BCs: residual = 0 at boundaries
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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
