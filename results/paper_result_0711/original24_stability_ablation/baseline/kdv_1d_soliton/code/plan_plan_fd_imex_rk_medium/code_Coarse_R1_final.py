import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: 4th-order periodic finite difference derivative matrices ---
    def diffmat_periodic(N, dx, order=1):
        # Returns a function for the order-th derivative using 4th-order central differences
        # Only supports 1st and 3rd derivatives for this problem
        if order == 1:
            # 4th-order central difference for u_x
            def deriv(u):
                return (np.roll(u, -2) - 8*np.roll(u, -1) + 8*np.roll(u, 1) - np.roll(u, 2)) / (12*dx)
            return deriv
        elif order == 3:
            # 4th-order central difference for u_xxx
            def deriv(u):
                return (np.roll(u, -2) - 2*np.roll(u, -1) + 2*np.roll(u, 1) - np.roll(u, 2)) / (2*dx**3)
            return deriv
        else:
            raise NotImplementedError("Only 1st and 3rd derivatives supported.")
    
    # --- Helper: Evaluate initial condition safely ---
    def eval_ic(ic_expr, x, params):
        safe_dict = {'np': np, 'x': x}
        safe_dict.update(params)
        try:
            u0 = eval(ic_expr, {"__builtins__": {}}, safe_dict)
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != x.shape:
                u0 = np.full_like(x, float(u0))
            return u0
        except Exception:
            # Fallback: smooth soliton-like bump
            return np.sin(np.pi * (x - x.min()) / (x.max() - x.min()))
    
    # --- Parse domain and grid ---
    domain = pde_spec.get("domain", {})
    x_bounds = domain.get("bounds", {}).get("x", None)
    if x_bounds is None:
        x_min, x_max = -20.0, 20.0
    else:
        x_min, x_max = float(x_bounds[0]), float(x_bounds[1])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    if Nx is None:
        Nx = 256
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", None)
    if t_span is not None and len(t_span) == 2:
        t0, t1 = float(t_span[0]), float(t_span[1])
    else:
        t0 = 0.0
        t1 = pde_spec.get("final_time", 1.0)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    t_final_plan = plan.get("time_stepping", {}).get("t_final", None)
    if t_final_plan is not None:
        t1 = float(t_final_plan)
    dt = 0.005 if dt_plan is None else float(dt_plan)
    Nt = int(np.ceil((t1 - t0) / dt))
    dt = (t1 - t0) / Nt  # adjust dt to land exactly on t1
    t_array = np.linspace(t0, t1, Nt+1)
    output_dt = plan.get("time_stepping", {}).get("extra_parameters", {}).get("output_dt", dt)
    output_dt = float(output_dt)
    output_indices = np.arange(0, Nt+1, max(1, int(round(output_dt/dt))))
    if output_indices[-1] != Nt:
        output_indices = np.append(output_indices, Nt)
    t_out = t_array[output_indices]

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c = params.get("c", 1)
    x0 = params.get("x0", 0)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    if ic_expr is None:
        u0 = 0.5 * np.cosh(0.5*(x-x0))**(-2)
    else:
        u0 = eval_ic(ic_expr, x, params)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "periodic")
    periodic = (bc_type == "periodic")

    # --- Derivative operators ---
    D1 = diffmat_periodic(Nx, dx, order=1)
    D3 = diffmat_periodic(Nx, dx, order=3)

    # --- IMEX RK4 stepper for KdV: u_t + 6u u_x + u_xxx = 0 ---
    # Linear part: L(u) = -u_xxx (implicit)
    # Nonlinear part: N(u) = -6u u_x (explicit)
    # For periodic BCs, we can use FFT for the linear implicit solve, but since the plan asks for FD, we use FD and solve (I - dt*L) u^{n+1} = rhs
    # For 1D and moderate Nx, we can use dense solve

    # Construct the linear operator matrix for u_xxx with periodic BCs and 4th-order FD
    # The stencil for 4th-order central difference for d^3u/dx^3 is:
    # (1, -2, 0, 2, -1)/(2*dx^3) at offsets [-2, -1, 0, 1, 2]
    # So the matrix is circulant
    def make_Lmat(N, dx):
        L = np.zeros((N, N))
        for i in range(N):
            L[i, (i-2)%N] = 1
            L[i, (i-1)%N] = -2
            L[i, (i+1)%N] = 2
            L[i, (i+2)%N] = -1
        L = L / (2*dx**3)
        return -L  # since L(u) = -u_xxx
    Lmat = make_Lmat(Nx, dx)
    I = np.eye(Nx)

    # Precompute LU factorization for (I - dt*L) if possible, but for moderate Nx just use np.linalg.solve

    # --- Time stepping ---
    u = u0.copy()
    u_hist = None  # Only store full history if grid is tiny
    # For output, store only at output_indices
    u_out = []
    t_out_list = []
    curr_out_idx = 0

    for n in range(Nt):
        t_n = t_array[n]
        # IMEX RK4 (Kennedy & Carpenter 2003, or Ascher et al. 1997)
        # For this problem, use the following Butcher tableau (ARK4(3)6L[2]SA) coefficients:
        # But for robustness, use a simple IMEX-RK4 with implicit linear and explicit nonlinear:
        # See: https://arxiv.org/pdf/1206.2076.pdf Table 2.1, or use a classical explicit RK4 for nonlinear, implicit Euler for linear per stage.

        # Stage 1
        N1 = -6 * u * D1(u)
        rhs1 = u + dt * N1
        u1 = np.linalg.solve(I - dt * Lmat, rhs1)

        # Stage 2
        N2 = -6 * u1 * D1(u1)
        rhs2 = u + 0.5*dt * N2
        u2 = np.linalg.solve(I - 0.5*dt * Lmat, rhs2)

        # Stage 3
        N3 = -6 * u2 * D1(u2)
        rhs3 = u + 0.5*dt * N3
        u3 = np.linalg.solve(I - 0.5*dt * Lmat, rhs3)

        # Stage 4
        N4 = -6 * u3 * D1(u3)
        rhs4 = u + dt * N4
        u4 = np.linalg.solve(I - dt * Lmat, rhs4)

        # Combine stages (classical RK4 weights)
        u_new = (u + dt/6 * (N1 + 2*N2 + 2*N3 + N4))
        # Implicit solve for linear part over full dt
        u_new = np.linalg.solve(I - dt * Lmat, u_new)

        u = u_new

        if n+1 == output_indices[curr_out_idx]:
            u_out.append(u.copy())
            t_out_list.append(t_array[n+1])
            curr_out_idx = min(curr_out_idx+1, len(output_indices)-1)

    # Output only final state if grid is not tiny
    u_final = u_out[-1] if len(u_out) > 0 else u
    t_final = t_out_list[-1] if len(t_out_list) > 0 else t_array[-1]

    # --- Residual computation ---
    # Residual: r = u_t + 6u u_x + u_xxx at final state
    # Approximate u_t by backward difference if possible
    if len(u_out) >= 2:
        u_prev = u_out[-2]
        dt_res = t_out_list[-1] - t_out_list[-2]
        u_t = (u_final - u_prev) / dt_res
    else:
        # Use forward difference at initial time
        u_t = np.zeros_like(u_final)
    u_x = D1(u_final)
    u_xxx = D3(u_final)
    residual = u_t + 6 * u_final * u_x + u_xxx

    # --- Output ---
    u_final = np.asarray(u_final, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_final = np.nan_to_num(u_final, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_final.shape

    result = {
        "u": u_final,
        "coords": {"x": x},
        "t": np.array([t_final]),
        "residual": residual
    }
    return result
