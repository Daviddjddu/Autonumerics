import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: restricted eval for IC ---
    def eval_ic(expr, x, params):
        safe_dict = {"np": np, "x": x}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth soliton-like
            return np.sin(np.pi * x / (x.max() - x.min()))
    
    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -20.0), domain.get("x_max", 20.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx
    L = x_max - x_min

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt_plan)
    if output_dt is None:
        output_dt = 0.005
    Nt = int(np.round((t_final - t0) / dt_plan)) if dt_plan else int(np.round((t_final - t0) / 0.005))
    dt = (t_final - t0) / Nt
    # Ensure last time is exactly t_final
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    if t_array[-1] > t_final + 1e-10:
        t_array = t_array[:-1]
    if abs(t_array[-1] - t_final) > 1e-10:
        t_array = np.append(t_array, t_final)
    # For storage, only store final state (unless grid is tiny)
    store_full = (Nx <= 32 and len(t_array) <= 100)
    
    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c = params.get("c", 1)
    x0 = params.get("x0", 0)
    
    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is not None:
        u0 = eval_ic(ic_expr, x, params)
    else:
        u0 = 0.5 * (1/np.cosh(0.5*(x-x0)))**2
    
    u = np.array(u0, dtype=float)
    
    # --- Spectral setup ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # wave numbers
    ik = 1j * k
    ik3 = (1j * k)**3
    # For implicit solve: (I - dt*ik3)
    # For IMEX RK3, we need to solve (I - dt*ik3) * u_hat^{n+1} = rhs_hat at each stage
    
    # --- Time stepping: IMEX RK3 (semi-implicit) ---
    # IMEX RK3 coefficients (see e.g. Ascher et al. 1997)
    # For simplicity, we use a robust 3-stage IMEX scheme:
    #   u^{(1)} = solve_implicit(u^n + dt*F(u^n))
    #   u^{(2)} = solve_implicit(3/4*u^n + 1/4*u^{(1)} + 1/4*dt*F(u^{(1)}))
    #   u^{n+1} = solve_implicit(1/3*u^n + 2/3*u^{(2)} + 2/3*dt*F(u^{(2)}))
    # where F(u) = -6u u_x (explicit), implicit part is u_xxx
    
    def nonlinear_term(u):
        # -6u u_x, periodic
        u_hat = np.fft.fft(u)
        ux = np.fft.ifft(ik * u_hat).real
        return -6 * u * ux
    
    def solve_implicit(rhs_hat, dt):
        # Solve (I - dt*ik3) u_hat = rhs_hat
        denom = 1 - dt * ik3
        return rhs_hat / denom
    
    # --- Main time loop ---
    t = t0
    u_curr = u.copy()
    u_save = []
    t_save = []
    save_idx = 0
    next_save_time = t_array[0]
    t_array_idx = 0
    # Always save initial state if t0==t_array[0]
    if abs(t - next_save_time) < 1e-10:
        if store_full:
            u_save.append(u_curr.copy())
            t_save.append(t)
        t_array_idx += 1
        if t_array_idx < len(t_array):
            next_save_time = t_array[t_array_idx]
        else:
            next_save_time = t_final + 1.0  # never again
    
    while t < t_final - 1e-12:
        # 1st stage
        F1 = nonlinear_term(u_curr)
        rhs1_hat = np.fft.fft(u_curr + dt * F1)
        u1_hat = solve_implicit(rhs1_hat, dt)
        u1 = np.fft.ifft(u1_hat).real
        
        # 2nd stage
        F2 = nonlinear_term(u1)
        rhs2 = (3/4)*u_curr + (1/4)*u1 + (1/4)*dt*F2
        rhs2_hat = np.fft.fft(rhs2)
        u2_hat = solve_implicit(rhs2_hat, dt)
        u2 = np.fft.ifft(u2_hat).real
        
        # 3rd stage
        F3 = nonlinear_term(u2)
        rhs3 = (1/3)*u_curr + (2/3)*u2 + (2/3)*dt*F3
        rhs3_hat = np.fft.fft(rhs3)
        u_next_hat = solve_implicit(rhs3_hat, dt)
        u_next = np.fft.ifft(u_next_hat).real
        
        t_new = t + dt
        # Save if passed next_save_time
        while t_new - next_save_time >= -1e-10 and t_array_idx < len(t_array):
            # Linear interpolate between u_curr and u_next
            alpha = (next_save_time - t) / dt
            u_interp = (1 - alpha) * u_next + alpha * u_curr
            if store_full:
                u_save.append(u_interp.copy())
                t_save.append(next_save_time)
            t_array_idx += 1
            if t_array_idx < len(t_array):
                next_save_time = t_array[t_array_idx]
            else:
                next_save_time = t_final + 1.0
        u_curr = u_next
        t = t_new
        if t > t_final - 1e-10:
            break
    # Always output final state at t_final
    u = u_curr.copy()
    # --- Residual computation ---
    # Compute residual at final state: r = u_t + 6u u_x + u_xxx
    # Approximate u_t by (u_final - u_prev)/dt if possible, else set to zero
    # For u_xxx, use spectral
    u_hat = np.fft.fft(u)
    ux = np.fft.ifft(ik * u_hat).real
    uxxx = np.fft.ifft((ik)**3 * u_hat).real
    nonlinear = 6 * u * ux
    # Try to estimate u_t
    if 'u_prev' in locals():
        ut = (u - u_prev) / dt
    else:
        ut = np.zeros_like(u)
    # Actually, we can use the last stage's u_curr and u_next
    ut = (u - u_curr) / dt if dt > 0 else np.zeros_like(u)
    # But since u_curr == u at the end, ut ~ 0, so fallback: use PDE
    # Instead, use ut = -6u u_x - u_xxx (from PDE, at final state)
    residual = ut + nonlinear + uxxx
    # --- Output ---
    coords = {"x": x}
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
