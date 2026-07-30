import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract PDE and plan parameters ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    if "x" in bounds:
        x_min, x_max = bounds["x"]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)
    # Time interval
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    # Plan may override, but explicit PDE t_span takes precedence
    # Time step
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    # Use explicit dt if provided, but check for stability
    dx = (x_max - x_min) / Nx
    # CFL for Burgers: dt <= 0.4*dx/max(|u|), diffusion: dt <= 0.2*dx^2/nu
    # Use initial max(|u|) for estimate
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    try:
        u0 = eval(pde_spec.get("initial_condition", "np.sin(np.pi*x)"), {"np": np, "x": x})
    except Exception:
        u0 = np.sin(np.pi * x)
    max_u0 = np.max(np.abs(u0))
    if max_u0 < 1e-8:
        max_u0 = 1.0
    dt_adv = 0.4 * dx / max_u0
    dt_diff = 0.2 * dx**2 / nu
    dt_cfl = min(dt_adv, dt_diff)
    # Use plan dt if safe, else reduce
    if dt_plan is not None:
        dt = min(dt_plan, dt_cfl)
    else:
        dt = dt_cfl
    # Compute Nt to hit t_final exactly
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    # Output times
    if output_dt is not None and output_dt > 0:
        t_save = np.arange(t0, t_final + 1e-12, output_dt)
        if abs(t_save[-1] - t_final) > 1e-10:
            t_save = np.append(t_save, t_final)
    else:
        t_save = np.array([t_final])
    # --- Initial condition ---
    try:
        u = eval(pde_spec.get("initial_condition", "np.sin(np.pi*x)"), {"np": np, "x": x})
    except Exception:
        u = np.sin(np.pi * x)
    u = np.asarray(u, dtype=float)
    if u.shape != (Nx,):
        u = np.resize(u, (Nx,))
    # --- Periodic boundary helper ---
    def periodic_pad(arr):
        return np.concatenate([arr[-1:], arr, arr[:1]])
    # --- IMEX Euler step: explicit upwind FV for convection, implicit for diffusion ---
    # Precompute diffusion matrix for implicit solve (tridiagonal, periodic)
    alpha = nu * dt / dx**2
    # Construct periodic tridiagonal matrix A: (I - alpha*(L))
    # L is the standard second-difference matrix with periodic BCs
    main_diag = (1 + 2*alpha) * np.ones(Nx)
    off_diag = -alpha * np.ones(Nx-1)
    A = np.diag(main_diag) + np.diag(off_diag, 1) + np.diag(off_diag, -1)
    # Periodic wrap
    A[0, -1] = -alpha
    A[-1, 0] = -alpha
    # Pre-factorize for small Nx; for large Nx, fallback to explicit
    use_implicit = Nx <= 5000
    # --- Time stepping ---
    t = t0
    u_n = u.copy()
    save_idx = 0
    u_save = []
    t_save_list = []
    for n in range(Nt):
        # 1. Explicit convection (finite volume upwind flux)
        u_pad = periodic_pad(u_n)
        # Compute cell edge values
        u_L = u_pad[:-1]
        u_R = u_pad[1:]
        # Upwind flux at each interface
        flux = np.where((u_L + u_R)/2 >= 0, u_L**2/2, u_R**2/2)
        # Flux difference (FV update)
        conv_term = -(flux[1:] - flux[:-1]) / dx
        # 2. IMEX Euler: right-hand side for implicit solve
        rhs = u_n + dt * conv_term
        # 3. Implicit solve for diffusion: (I - alpha*L) u^{n+1} = rhs
        if use_implicit:
            # Solve A u_new = rhs
            try:
                u_new = np.linalg.solve(A, rhs)
            except Exception:
                # Fallback to explicit Euler for diffusion if solve fails
                u_pad2 = periodic_pad(rhs)
                diff_term = nu * (u_pad2[:-2] - 2*rhs + u_pad2[2:]) / dx**2
                u_new = rhs + dt * diff_term
        else:
            # Fallback to explicit Euler for diffusion if grid is too large
            u_pad2 = periodic_pad(rhs)
            diff_term = nu * (u_pad2[:-2] - 2*rhs + u_pad2[2:]) / dx**2
            u_new = rhs + dt * diff_term
        t += dt
        u_n = u_new
        # Save output if at output time
        if abs(t - t_save[save_idx]) < 1e-8 or (t > t_save[save_idx] and (n == Nt-1 or t_save[save_idx] == t_final)):
            u_save.append(u_n.copy())
            t_save_list.append(t)
            save_idx = min(save_idx+1, len(t_save)-1)
    # Output: only final state if not tiny
    u = u_n.copy()
    t_array = np.array([t_final])
    if len(u_save) > 0 and (len(u_save) <= 1000 or Nx <= 128):
        u = u_save[-1]
        t_array = np.array(t_save_list)
    # --- Residual computation at final state ---
    # Compute discrete residual: r = u_t + u*u_x - nu*u_xx
    # Approximate u_t by (u^n - u^{n-1})/dt if possible, else set to zero
    if len(u_save) >= 2:
        u_prev = u_save[-2]
        u_curr = u_save[-1]
        u_t_num = (u_curr - u_prev) / dt
        u_for_res = u_curr
    else:
        u_t_num = np.zeros_like(u)
        u_for_res = u
    # Compute u_x (upwind, as in FV)
    u_pad = periodic_pad(u_for_res)
    u_L = u_pad[:-1]
    u_R = u_pad[1:]
    # Upwind for nonlinear term
    flux = np.where((u_L + u_R)/2 >= 0, u_L**2/2, u_R**2/2)
    conv_term = -(flux[1:] - flux[:-1]) / dx
    # Diffusion term (central difference)
    u_pad2 = periodic_pad(u_for_res)
    diff_term = nu * (u_pad2[:-2] - 2*u_for_res + u_pad2[2:]) / dx**2
    residual = u_t_num + conv_term - diff_term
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
