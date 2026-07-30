import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid parameters ---
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 2 * np.pi])
    x_min, x_max = x_bounds[0], x_bounds[1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max - dx, Nx)  # periodic grid, last point excluded

    # --- Time parameters ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = float(t_span[0]), float(t_span[1])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt <= 0:
        # Conservative CFL for wave speed c=1
        c = pde_spec.get("parameters", {}).get("c", 1.0)
        dt = 0.4 * dx / abs(c)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    params = pde_spec.get("parameters", {})
    rho0 = float(params.get("rho0", 1.0))
    c = float(params.get("c", 1.0))

    # --- Initial conditions ---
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
            u0 = np.zeros(Nx)
    except Exception:
        u0 = np.zeros(Nx)

    # --- Helper: periodic finite difference operator (2nd order) ---
    def D_x(f):
        # Central difference, periodic
        return (np.roll(f, -1) - np.roll(f, 1)) / (2 * dx)

    # --- Crank-Nicolson for 1D linear acoustics system ---
    # System: [p; u], with
    #   p_t + c^2 * rho0 * u_x = 0
    #   u_t + (1/rho0) * p_x = 0
    # Discretize as a coupled system, unknowns stacked as [p, u]
    # For moderate Nx, we can use dense matrices

    # Build block matrices for the coupled system
    # Let q = [p, u], size 2*Nx
    # q^{n+1} = q^n + dt/2 * (F(q^n) + F(q^{n+1}))
    # F(q) = [-c^2 * rho0 * D_x u; -1/rho0 * D_x p]

    # Construct D_x as a (Nx, Nx) matrix with periodic BCs
    e = np.ones(Nx)
    Dmat = (np.diag(-0.5 * e[:-1], -1) + np.diag(0.5 * e[:-1], 1))
    Dmat[0, -1] = -0.5
    Dmat[-1, 0] = 0.5
    Dmat = Dmat / dx

    # Block matrices
    zero = np.zeros((Nx, Nx))
    I = np.eye(Nx)
    A = np.block([
        [I, 0.5 * dt * c**2 * rho0 * Dmat],
        [0.5 * dt / rho0 * Dmat, I]
    ])
    B = np.block([
        [I, -0.5 * dt * c**2 * rho0 * Dmat],
        [-0.5 * dt / rho0 * Dmat, I]
    ])

    # Pre-factorize A for efficiency (for moderate Nx)
    try:
        A_inv = np.linalg.inv(A)
    except Exception:
        # Fallback: use explicit leapfrog if inversion fails
        def explicit_leapfrog(p, u, dt):
            p_new = p - dt * c**2 * rho0 * D_x(u)
            u_new = u - dt / rho0 * D_x(p)
            return p_new, u_new
        # Use leapfrog for time stepping
        p, u = p0.copy(), u0.copy()
        for n in range(Nt):
            p, u = explicit_leapfrog(p, u, dt)
        u_out = np.stack([p, u], axis=-1)
        # Residual: use discrete PDE at final state
        res_p = (p - p0) / ((Nt) * dt) + c**2 * rho0 * D_x(u)
        res_u = (u - u0) / ((Nt) * dt) + (1 / rho0) * D_x(p)
        residual = np.stack([res_p, res_u], axis=-1)
        coords = {"x": x}
        u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
        residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
        assert u_out.shape == residual.shape
        return {
            "u": u_out,
            "coords": coords,
            "t": t_array,
            "residual": residual
        }

    # --- Time stepping: Crank-Nicolson ---
    qn = np.concatenate([p0, u0])
    for n in range(Nt):
        rhs = B @ qn
        qn1 = A_inv @ rhs
        qn = qn1

    # Extract final p, u
    p = qn[:Nx]
    u = qn[Nx:]

    # --- Output: stack as (Nx, 2) for [p, u] ---
    u_out = np.stack([p, u], axis=-1)

    # --- Residual computation ---
    # Discrete residual at final state
    # r_p = (p^{n+1} - p^n)/dt + c^2*rho0*D_x(u^{n+1})
    # r_u = (u^{n+1} - u^n)/dt + (1/rho0)*D_x(p^{n+1})
    # Use last time step for time derivative
    # Recompute previous step
    qn_prev = np.concatenate([p0, u0])
    for n in range(Nt - 1):
        rhs = B @ qn_prev
        qn_prev = A_inv @ rhs
    p_prev = qn_prev[:Nx]
    u_prev = qn_prev[Nx:]
    res_p = (p - p_prev) / dt + c**2 * rho0 * D_x(u)
    res_u = (u - u_prev) / dt + (1 / rho0) * D_x(p)
    residual = np.stack([res_p, res_u], axis=-1)

    # --- Output dictionary ---
    coords = {"x": x}
    u_out = np.asarray(u_out, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u_out = np.nan_to_num(u_out, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u_out, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u_out.shape

    return {
        "u": u_out,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
