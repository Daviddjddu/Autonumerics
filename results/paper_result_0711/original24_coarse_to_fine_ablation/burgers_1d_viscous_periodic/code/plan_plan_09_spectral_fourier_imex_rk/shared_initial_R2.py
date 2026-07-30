import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    L = x_max - x_min

    # --- PDE parameters ---
    nu = pde_spec.get("parameters", {}).get("nu", 0.01)

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = float(pde_spec.get("final_time", t1))
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", None)
    if output_dt is None:
        output_dt = t_final - t0
    # Use dt from plan if present, but ensure we hit t_final exactly
    if dt_plan is not None:
        Nt = int(np.ceil((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative dt for Burgers with spectral: dt <= 0.4*dx/max(|u|), but use plan's dt if possible
        dx = L / Nx
        dt = 0.001
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt

    # Output times
    t_array = np.arange(t0, t_final + 1e-12, output_dt)
    if t_array[-1] < t_final - 1e-10:
        t_array = np.append(t_array, t_final)
    t_array = np.unique(np.round(t_array, 10))
    # Internal time stepping
    t_steps = np.linspace(t0, t_final, Nt + 1)

    # --- Spatial grid ---
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = L / Nx
    coords = {"x": x}

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros(Nx)
    safe_dict = {"np": np, "x": x}
    try:
        if ic_expr is not None:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.zeros(Nx)
    except Exception:
        # Fallback
        u0 = np.sin(2 * np.pi * x)

    # --- Spectral wavenumbers ---
    k = 2 * np.pi * np.fft.fftfreq(Nx, d=dx)  # shape (Nx,)
    k2 = k ** 2

    # --- Dealiasing mask (2/3 rule) ---
    dealias = plan.get("spatial_discretization", {}).get("extra_parameters", {}).get("dealiasing", "2/3 rule")
    if dealias == "2/3 rule":
        k_cut = (2.0 / 3.0) * (Nx // 2)
        mask = np.abs(np.fft.fftfreq(Nx)) < (2.0 / 3.0) * 0.5
        # More robust: zero out highest 1/3 of modes
        dealias_mask = np.zeros(Nx, dtype=bool)
        cutoff = int(Nx // 3)
        dealias_mask[:Nx//2 - cutoff] = True
        dealias_mask[Nx//2 + cutoff:] = True
    else:
        dealias_mask = np.ones(Nx, dtype=bool)

    # --- IMEX RK(3,3,3) coefficients (Kennedy & Carpenter 2003) ---
    # Explicit tableau (for convection)
    aE = np.array([
        [0,   0,   0],
        [0.5, 0,   0],
        [-1,  2,   0]
    ])
    bE = np.array([1/6, 2/3, 1/6])
    cE = np.array([0, 0.5, 1.0])

    # Diagonal implicit tableau (for diffusion)
    aI = np.array([
        [0.5, 0,   0],
        [0,   0.5, 0],
        [0,   0,   1.0]
    ])
    bI = np.array([1/6, 2/3, 1/6])
    cI = np.array([0.5, 0.5, 1.0])

    # --- Helper functions ---
    def nonlinear_rhs(u_phys):
        # Compute u * u_x in physical space, dealias
        u_hat = np.fft.fft(u_phys)
        u_hat_dealias = u_hat * dealias_mask
        u_phys_dealias = np.fft.ifft(u_hat_dealias).real
        ux_hat = 1j * k * u_hat_dealias
        ux_phys = np.fft.ifft(ux_hat).real
        return -u_phys_dealias * ux_phys

    def implicit_solve(u_hat, rhs_hat, alpha):
        # Solve (1 - alpha*nu*k^2) * u_hat_new = u_hat + alpha*rhs_hat
        denom = 1.0 + alpha * nu * k2
        return (u_hat + alpha * rhs_hat) / denom

    # --- Time stepping ---
    u = u0.copy()
    u_hat = np.fft.fft(u)
    t_cur = t0
    output_idx = 0
    u_out = None
    save_outputs = (len(t_array) <= 1000 and Nx <= 128)
    if save_outputs:
        u_out = np.zeros((len(t_array), Nx))
        u_out[0] = u0.copy()
        output_idx = 1

    for n in range(Nt):
        t_stage = t_cur
        u_stage = u.copy()
        u_hat_stage = np.fft.fft(u_stage)
        rhsE = []
        rhsI = []
        u_stage_list = [u_stage]
        u_hat_stage_list = [u_hat_stage]
        # 3-stage IMEX RK
        for s in range(3):
            # Explicit part: convection
            if s == 0:
                u_exp = u_stage
            else:
                u_exp = u_stage_list[s]
            t_exp = t_cur + cE[s] * dt
            fE = nonlinear_rhs(u_exp)
            rhsE.append(fE)
            # Implicit part: diffusion
            if s == 0:
                rhs_sum = u_hat_stage + dt * aI[s, s] * np.fft.fft(fE)
            else:
                rhs_sum = u_hat_stage_list[s] + dt * aI[s, s] * np.fft.fft(fE)
            # IMEX: treat diffusion implicitly
            alpha = dt * aI[s, s]
            u_hat_new = implicit_solve(u_hat_stage_list[s], dt * aE[s, :s+1] @ [np.fft.fft(rhsE[j]) for j in range(s+1)], alpha)
            u_new = np.fft.ifft(u_hat_new).real
            u_stage_list.append(u_new)
            u_hat_stage_list.append(u_hat_new)
        # Combine stages for next step
        # Explicit part
        FEs = [nonlinear_rhs(u_stage_list[i]) for i in range(1, 4)]
        FE_sum = sum(bE[i] * FEs[i] for i in range(3))
        # Implicit part
        u_hat_n = np.fft.fft(u)
        rhs_hat = np.fft.fft(u + dt * FE_sum)
        u_hat_np1 = implicit_solve(u_hat_n, dt * 0, dt)
        u = np.fft.ifft(u_hat_np1).real
        t_cur += dt
        # Save output if needed
        if save_outputs and output_idx < len(t_array):
            t_next = t_array[output_idx]
            if t_cur + 1e-10 >= t_next:
                u_out[output_idx] = u.copy()
                output_idx += 1

    # --- Output selection ---
    if save_outputs:
        # Interpolate to exact t_final if needed
        if abs(t_array[-1] - t_cur) > 1e-8:
            u = u_out[-1]
        else:
            u = u_out[output_idx-1]
    else:
        u = u.copy()

    # --- Residual computation ---
    # Compute residual at final time: r = u_t + u u_x - nu u_xx
    # Approximate u_t by backward difference if possible
    # Otherwise, use spatial operator only
    u_hat = np.fft.fft(u)
    ux_hat = 1j * k * u_hat
    uxx_hat = -k2 * u_hat
    ux = np.fft.ifft(ux_hat).real
    uxx = np.fft.ifft(uxx_hat).real
    convection = u * ux
    diffusion = nu * uxx
    # Approximate u_t
    if save_outputs and len(t_array) >= 2:
        dt_res = t_array[-1] - t_array[-2]
        u_prev = u_out[-2]
        ut = (u - u_prev) / dt_res
        residual = ut + convection - diffusion
    else:
        # No time difference available, use spatial residual only
        residual = convection - diffusion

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
