import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, last point not repeated

    # --- Time stepping info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust dt to land exactly on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: conservative dt for wave eqn
        c = pde_spec.get("parameters", {}).get("c", 1.0)
        dt = 0.4 * dx / abs(c)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # --- Initial condition ---
    ic = pde_spec.get("initial_condition", {})
    # Evaluate initial p(x)
    try:
        p0 = eval(ic.get("p", "np.sin(x)"), {"np": np, "x": x, "rho0": rho0, "c": c})
        p0 = np.asarray(p0, dtype=float)
        if p0.shape != (Nx,):
            raise ValueError
    except Exception:
        p0 = np.sin(x)
    # Evaluate initial u(x)
    try:
        u0 = eval(ic.get("u", "0"), {"np": np, "x": x, "rho0": rho0, "c": c})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nx,):
            u0 = np.zeros_like(x)
    except Exception:
        u0 = np.zeros_like(x)

    # --- Helper: periodic central difference ---
    def diff_periodic(f):
        # 2nd order central difference, periodic
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- Build block system matrices for Crank-Nicolson ---
    # For each time step, solve:
    # [p^{n+1}]   [p^n]   dt/2 * (rhs at n+1 + rhs at n)
    # [u^{n+1}] = [u^n] + ...
    # System: [I   dt/2*c^2*rho0*D ] [p^{n+1}]   [p^n]   -dt/2*c^2*rho0*D [p^n]
    #         [dt/2/rho0*D   I    ] [u^{n+1}] = [u^n] -dt/2/rho0*D [u^n]
    # where D is the periodic central difference matrix

    # Construct D: periodic central difference matrix
    D = np.zeros((Nx, Nx))
    for i in range(Nx):
        D[i, (i - 1) % Nx] = -0.5 / dx
        D[i, (i + 1) % Nx] = 0.5 / dx

    I = np.eye(Nx)
    zero = np.zeros((Nx, Nx))

    # Block matrices for 2xNx system
    # Left-hand side: (I - dt/2 * A)
    # Right-hand side: (I + dt/2 * A)
    # where A is the block operator
    # A = [ 0,         -c^2*rho0*D ]
    #     [ -1/rho0*D, 0         ]
    A = np.block([
        [zero,           -c**2 * rho0 * D],
        [-(1.0 / rho0) * D, zero]
    ])

    LHS = np.eye(2 * Nx) - 0.5 * dt * A
    RHS = np.eye(2 * Nx) + 0.5 * dt * A

    # Pre-factorize LHS for efficiency (dense, but Nx=64 is OK)
    try:
        LHS_inv = np.linalg.inv(LHS)
    except np.linalg.LinAlgError:
        # fallback: use np.linalg.solve each step
        LHS_inv = None

    # --- Time stepping ---
    uvec = np.zeros((2 * Nx,))
    uvec[:Nx] = p0
    uvec[Nx:] = u0

    for n in range(Nt):
        rhs = RHS @ uvec
        if LHS_inv is not None:
            uvec_new = LHS_inv @ rhs
        else:
            uvec_new = np.linalg.solve(LHS, rhs)
        uvec = uvec_new

    p_final = uvec[:Nx]
    u_final = uvec[Nx:]

    # --- Residual computation ---
    # Compute residual at final state:
    # r_p = (p_final - p_prev)/dt + c^2 * rho0 * u_x
    # r_u = (u_final - u_prev)/dt + (1/rho0) * p_x
    # Since we only have final state, use discrete spatial operator at final state
    # Use backward difference for time derivative (approximate)
    # For residual, use the last time step
    # Recompute previous step for residual
    uvec_prev = np.zeros((2 * Nx,))
    uvec_prev[:Nx] = p0
    uvec_prev[Nx:] = u0
    for n in range(Nt - 1):
        rhs = RHS @ uvec_prev
        if LHS_inv is not None:
            uvec_prev = LHS_inv @ rhs
        else:
            uvec_prev = np.linalg.solve(LHS, rhs)
    p_prev = uvec_prev[:Nx]
    u_prev = uvec_prev[Nx:]

    # Compute spatial derivatives at final state
    u_x = D @ u_final
    p_x = D @ p_final

    r_p = (p_final - p_prev) / dt + c**2 * rho0 * u_x
    r_u = (u_final - u_prev) / dt + (1.0 / rho0) * p_x

    # Stack residual as (2, Nx) for output
    residual = np.stack([r_p, r_u], axis=0)
    u = np.stack([p_final, u_final], axis=0)

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    coords = {"x": x}
    return {
        "u": u,
        "coords": coords,
        "t": np.array([t_final]),
        "residual": residual
    }
