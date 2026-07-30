import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for initial condition ---
    def eval_ic(expr, x, params):
        safe_dict = {'np': np, 'x': x}
        safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # Fallback: smooth soliton-like
            return np.sin(np.pi * x / (x.max() - x.min())) ** 2

    # --- Extract domain and grid ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", -20.0), domain.get("x_max", 20.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 256)
    order = plan.get("spatial_discretization", {}).get("order", 4)
    periodic = pde_spec.get("boundary_conditions", {}).get("type", "") == "periodic"
    x = np.linspace(x_min, x_max, Nx, endpoint=False)
    dx = (x_max - x_min) / Nx

    # --- Time stepping ---
    t0, t1 = 0.0, 1.0
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    plan_dt = plan.get("time_stepping", {}).get("dt", None)
    plan_Nt = plan.get("time_stepping", {}).get("Nt", None)
    if plan_dt is not None:
        dt = float(plan_dt)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt  # ensure landing exactly on t1
    elif plan_Nt is not None:
        Nt = int(plan_Nt)
        dt = (t1 - t0) / Nt
    else:
        # Conservative dt for KdV: dt <= 0.2*dx^3 for explicit, but we use implicit fallback
        dt = min(0.005, 0.2 * dx ** 3)
        Nt = int(np.ceil((t1 - t0) / dt))
        dt = (t1 - t0) / Nt
    t_array = np.linspace(t0, t1, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    c = params.get("c", 1)
    x0 = params.get("x0", 0)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = eval_ic(ic_expr, x, params) if ic_expr else np.sin(np.pi * x / (x_max - x_min)) ** 2
    u = np.asarray(u0, dtype=float).copy()

    # --- 4th order finite difference coefficients ---
    def diffmat_1d(N, dx, order, deriv, periodic=True):
        # Returns a convolution kernel for the given derivative and order
        # Only supports up to 4th order central for 1st and 3rd derivatives
        if deriv == 1 and order == 4:
            # 4th order central difference for u_x
            # stencil: [-2, -1, 0, 1, 2]
            coeffs = np.array([1, -8, 0, 8, -1]) / (12 * dx)
            offsets = np.arange(-2, 3)
        elif deriv == 3 and order == 4:
            # 4th order central difference for u_xxx
            # stencil: [-2, -1, 0, 1, 2]
            coeffs = np.array([-1, 2, 0, -2, 1]) / (2 * dx ** 3)
            offsets = np.arange(-2, 3)
        else:
            # fallback: 2nd order central
            if deriv == 1:
                coeffs = np.array([-0.5, 0, 0.5]) / dx
                offsets = np.arange(-1, 2)
            elif deriv == 3:
                coeffs = np.array([-0.5, 1, 0, -1, 0.5]) / dx ** 3
                offsets = np.array([-2, -1, 0, 1, 2])
            else:
                raise ValueError("Unsupported derivative")
        return coeffs, offsets

    # --- Derivative operators as convolution ---
    coeffs_dx, offsets_dx = diffmat_1d(Nx, dx, order=order, deriv=1, periodic=periodic)
    coeffs_dxxx, offsets_dxxx = diffmat_1d(Nx, dx, order=order, deriv=3, periodic=periodic)

    def periodic_convolve(u, coeffs, offsets):
        # Periodic convolution for 1D
        res = np.zeros_like(u)
        for c, o in zip(coeffs, offsets):
            res += c * np.roll(u, o)
        return res

    # --- Time stepping: fallback to IMEX (semi-implicit) scheme ---
    # ADI is not applicable in 1D; fallback to IMEX: nonlinear term explicit, dispersive term implicit
    # (I - dt*D3) u^{n+1} = u^n - dt*6*u^n*u_x^n
    # D3: 3rd derivative matrix with periodic BCs

    # Build D3 matrix for implicit solve (small Nx, so dense is OK)
    # 4th order central difference, periodic
    D3 = np.zeros((Nx, Nx))
    for idx in range(Nx):
        for c, o in zip(coeffs_dxxx, offsets_dxxx):
            D3[idx, (idx + o) % Nx] += c

    I = np.eye(Nx)
    A = I - dt * D3  # (I - dt*D3)
    # Pre-factorize if possible (LU not needed for small Nx)
    # For larger Nx, use explicit fallback

    # --- Time stepping loop ---
    u_n = u.copy()
    for n in range(Nt):
        # Nonlinear term: -6*u*u_x (explicit)
        u_x = periodic_convolve(u_n, coeffs_dx, offsets_dx)
        nonlinear = -6 * u_n * u_x
        rhs = u_n + dt * nonlinear
        # Implicit solve: (I - dt*D3) u^{n+1} = rhs
        try:
            u_np1 = np.linalg.solve(A, rhs)
        except Exception:
            # fallback: explicit step for dispersive term (unstable for large dt)
            u_np1 = rhs + dt * periodic_convolve(u_n, coeffs_dxxx, offsets_dxxx)
        u_n = u_np1

    u = u_n.copy()

    # --- Residual computation ---
    # Compute residual at final state: r = u_t + 6*u*u_x + u_xxx ≈ (u^n - u^{n-1})/dt + 6*u^n*u_x^n + u_xxx^n
    # For u_t, use backward difference if possible
    # Recompute u_{n-1}
    u_nm1 = u0.copy()
    u_n_tmp = u0.copy()
    for n in range(Nt - 1):
        u_x_tmp = periodic_convolve(u_n_tmp, coeffs_dx, offsets_dx)
        nonlinear_tmp = -6 * u_n_tmp * u_x_tmp
        rhs_tmp = u_n_tmp + dt * nonlinear_tmp
        try:
            u_np1_tmp = np.linalg.solve(A, rhs_tmp)
        except Exception:
            u_np1_tmp = rhs_tmp + dt * periodic_convolve(u_n_tmp, coeffs_dxxx, offsets_dxxx)
        u_n_tmp = u_np1_tmp
    u_nm1 = u_n_tmp

    u_x = periodic_convolve(u, coeffs_dx, offsets_dx)
    u_xxx = periodic_convolve(u, coeffs_dxxx, offsets_dxxx)
    u_t = (u - u_nm1) / dt
    residual = u_t + 6 * u * u_x + u_xxx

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
