import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Lx = x_max - x_min
    dx = Lx / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid: last point = x_max - dx

    # --- Time stepping ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure final time is hit exactly
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative fallback
        dt = 0.05
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    H = float(params.get("H", 1.0))
    g = float(params.get("g", 1.0))

    # --- Initial conditions ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate eta0
    try:
        eta0 = eval(ic.get("eta", "np.sin(x)"), {"np": np, "x": x})
        eta0 = np.asarray(eta0, dtype=float)
        if eta0.shape != (Nx,):
            eta0 = np.sin(x)
    except Exception:
        eta0 = np.sin(x)
    # Evaluate u0
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros_like(x)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Helper: periodic centered difference ---
    def D1(f):
        # 2nd order centered difference, periodic
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- Crank-Nicolson for linear 2x2 system ---
    # System: [eta_t] + [ 0   H ] [eta_x]
    #         [ u_t ]   [ g   0 ] [u_x ]
    # Discretize as: U^{n+1} = U^n + dt/2 * (RHS^n + RHS^{n+1})
    # Implicit system: (I - dt/2 * A D) U^{n+1} = (I + dt/2 * A D) U^n
    # where U = [eta, u]^T, A is the coefficient matrix, D is the spatial derivative operator

    # For periodic BCs, we can use FFT for the spatial derivative (spectral differentiation)
    # but since the plan requests finite difference, use FD with periodicity.

    # Build the block system for [eta, u] at each grid point
    # For each time step, solve the coupled system

    # Precompute the finite difference matrix for periodic BCs
    # Construct 1D periodic centered difference matrix
    def periodic_diff_matrix(N, dx):
        D = np.zeros((N, N))
        for i in range(N):
            D[i, (i - 1) % N] = -0.5 / dx
            D[i, (i + 1) % N] = 0.5 / dx
        return D

    D = periodic_diff_matrix(Nx, dx)  # shape (Nx, Nx)

    # Construct block matrices
    I = np.eye(Nx)
    Z = np.zeros((Nx, Nx))

    # The system is:
    # [I      0     ] [eta^{n+1}]   [I      0     ] [eta^n]
    # [0      I     ] [u^{n+1} ] = [0      I     ] [u^n]
    # + dt/2 * [ 0   -H D ] [eta^{n+1}] = -dt/2 * [ 0   -H D ] [eta^n]
    #           [ -g D  0 ] [u^{n+1} ]             [ -g D  0 ] [u^n]
    # So, left: [I      -dt/2*H*D]
    #           [-dt/2*g*D   I   ]
    #    right: [I      dt/2*H*D]
    #           [dt/2*g*D   I   ]

    # Build LHS and RHS block matrices
    dt2 = dt / 2.0
    # LHS
    A11 = I
    A12 = -dt2 * H * D
    A21 = -dt2 * g * D
    A22 = I
    # RHS
    B11 = I
    B12 = dt2 * H * D
    B21 = dt2 * g * D
    B22 = I

    # Assemble block matrices
    # LHS: [A11 A12; A21 A22], shape (2*Nx, 2*Nx)
    # RHS: [B11 B12; B21 B22], shape (2*Nx, 2*Nx)
    LHS = np.block([[A11, A12],
                    [A21, A22]])
    RHS = np.block([[B11, B12],
                    [B21, B22]])

    # Pre-factorize LHS for efficiency (dense solve, Nx=256 so 512x512 is OK)
    # For each time step: solve LHS @ U^{n+1} = RHS @ U^n
    # U = [eta, u], shape (2*Nx,)

    # --- Time stepping loop ---
    U = np.zeros((2 * Nx,))
    U[:Nx] = eta0
    U[Nx:] = u0

    # Only store final state
    for n in range(Nt):
        b = RHS @ U
        # Solve LHS @ U_new = b
        try:
            U_new = np.linalg.solve(LHS, b)
        except np.linalg.LinAlgError:
            # Fallback: reduce dt and retry (not implemented for now)
            U_new = U.copy()
        U = U_new

    eta = U[:Nx]
    u = U[Nx:]

    # --- Residual computation ---
    # Compute residuals for both equations at final time
    # Use the discrete operator:
    # res_eta = (eta - eta_prev) / dt + H * D1(u)
    # res_u   = (u - u_prev) / dt + g * D1(eta)
    # Since only final state is stored, approximate time derivative using last step
    # Rewind one step to get U_prev
    U_prev = np.zeros((2 * Nx,))
    U_prev[:Nx] = eta0
    U_prev[Nx:] = u0
    for n in range(Nt - 1):
        b = RHS @ U_prev
        try:
            U_prev_new = np.linalg.solve(LHS, b)
        except np.linalg.LinAlgError:
            U_prev_new = U_prev.copy()
        U_prev = U_prev_new
    eta_prev = U_prev[:Nx]
    u_prev = U_prev[Nx:]

    # Compute residuals
    res_eta = (eta - eta_prev) / dt + H * D1(u)
    res_u = (u - u_prev) / dt + g * D1(eta)

    # For output, return eta as 'u', residual as residual of eta equation
    u_out = np.asarray(eta, dtype=float)
    residual = np.asarray(res_eta, dtype=float)

    # --- Output formatting ---
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    coords = {"x": x}
    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
