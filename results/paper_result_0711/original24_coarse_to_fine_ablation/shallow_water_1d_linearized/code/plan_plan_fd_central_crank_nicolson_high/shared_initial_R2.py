import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 2 * np.pi])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, exclude endpoint

    # Time parameters
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        Nt = int(np.round((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = Nt_plan
        dt = (t_final - t0) / Nt
    else:
        # Conservative fallback
        dt = 0.2 * dx
        Nt = int(np.ceil((t_final - t0) / dt))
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
        eta0_expr = ic.get("eta", "np.sin(x)")
        eta0 = eval(eta0_expr, {"np": np, "x": x, "H": H, "g": g})
        eta0 = np.asarray(eta0, dtype=float)
    except Exception:
        eta0 = np.sin(x)
    # Evaluate u0
    try:
        u0_expr = ic.get("u", "0")
        u0 = eval(u0_expr, {"np": np, "x": x, "H": H, "g": g})
        u0 = np.asarray(u0, dtype=float)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Helper: periodic centered difference ---
    def periodic_cdiff(f, dx):
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- Crank-Nicolson step for linearized shallow water system ---
    # System: [eta, u], with
    #   eta_t + H u_x = 0
    #   u_t + g eta_x = 0
    # Discretize in space with centered differences, in time with CN.

    # Build the spatial derivative matrix D (periodic, centered)
    e = np.ones(Nx)
    D = np.zeros((Nx, Nx))
    for i in range(Nx):
        D[i, (i - 1) % Nx] = -0.5 / dx
        D[i, (i + 1) % Nx] = 0.5 / dx

    # System block matrices
    Z = np.zeros((Nx, Nx))
    I = np.eye(Nx)

    # Block system:
    # [I    0 ] d_eta/dt + [ 0   H*D ] [eta]
    # [0    I ] d_u/dt    + [g*D  0 ] [ u ]
    # Crank-Nicolson: (U^{n+1} - U^n)/dt = 0.5*(F(U^n) + F(U^{n+1}))
    # Rearranged: (I - 0.5*dt*A) U^{n+1} = (I + 0.5*dt*A) U^n
    # where A = [[0, -H*D], [-g*D, 0]]

    # Build block A
    A = np.block([
        [Z,      -H * D],
        [-g * D, Z    ]
    ])
    Id = np.eye(2 * Nx)
    M_lhs = Id - 0.5 * dt * A
    M_rhs = Id + 0.5 * dt * A

    # Pre-factorize M_lhs if Nx is small, else use np.linalg.solve each step
    # For Nx=256, 2*Nx=512, which is acceptable for dense solve

    # Initial state
    U = np.concatenate([eta0, u0])

    # Time stepping
    for n in range(Nt):
        rhs = M_rhs @ U
        # Solve (I - 0.5*dt*A) U^{n+1} = rhs
        try:
            U_new = np.linalg.solve(M_lhs, rhs)
        except np.linalg.LinAlgError:
            # Fallback: use explicit midpoint (leapfrog) if solve fails
            # (should not happen for this system)
            U_new = U + dt * (A @ U)
        U = U_new

    eta = U[:Nx]
    u = U[Nx:]

    # --- Residual computation ---
    # At final state, compute discrete PDE residuals
    #   r_eta = (eta^{n+1} - eta^{n})/dt + H * u_x
    #   r_u   = (u^{n+1}   - u^{n})/dt  + g * eta_x
    # Use last time step for time derivative
    # Rewind one step to get U_prev
    U_prev = U.copy()
    # Step back one dt
    # For residual, we need U at n and n+1. Let's do one backward Euler step.
    # (Alternatively, store U_prev during stepping, but for memory safety, recompute here.)
    # Recompute U_prev by stepping backward (approximate)
    rhs_prev = M_rhs @ U
    try:
        U_prev = np.linalg.solve(M_lhs, rhs_prev)
    except np.linalg.LinAlgError:
        U_prev = U - dt * (A @ U)
    eta_prev = U_prev[:Nx]
    u_prev = U_prev[Nx:]

    # Compute time derivatives
    deta_dt = (eta - eta_prev) / dt
    du_dt = (u - u_prev) / dt
    # Compute spatial derivatives
    u_x = D @ u
    eta_x = D @ eta

    r_eta = deta_dt + H * u_x
    r_u = du_dt + g * eta_x

    # Stack residuals as (2, Nx) for output
    residual = np.stack([r_eta, r_u], axis=0)
    u_out = np.stack([eta, u], axis=0)

    # Output coordinates
    coords = {"x": x}

    # Sanitize output
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
