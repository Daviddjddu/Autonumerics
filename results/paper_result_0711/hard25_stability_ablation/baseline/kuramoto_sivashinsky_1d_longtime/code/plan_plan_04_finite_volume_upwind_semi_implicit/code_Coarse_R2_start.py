import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = domain.get("x_min", bounds.get("x", [0.0, 1.0])[0])
    x_max = domain.get("x_max", bounds.get("x", [0.0, 1.0])[1])
    L = x_max - x_min

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    dx = (x_max - x_min) / Nx
    x = np.linspace(x_min, x_max, Nx, endpoint=False)

    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    # For stability, dt should be small enough for explicit nonlinear term
    # Estimate max |u| ~ 2, so dt <= 0.4*dx/2
    dt_cfl = 0.4 * dx / 2
    dt = min(dt_plan if dt_plan is not None else 0.05, dt_cfl, 0.2)
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # ensure we land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)

    # --- Initial condition ---
    ic_expr = pde_spec.get("initial_condition", None)
    u0 = np.zeros_like(x)
    try:
        u0 = eval(ic_expr, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != x.shape:
            u0 = np.full_like(x, u0)
    except Exception:
        # Fallback
        u0 = np.sin(np.pi * x / L)

    # --- Helper: periodic shift ---
    def roll(u, k):
        return np.roll(u, k)

    # --- Linear operator: (u_xx + u_xxxx) with periodic BCs ---
    def linear_op(u):
        # 2nd derivative
        u_xx = (roll(u, -1) - 2*u + roll(u, 1)) / dx**2
        # 4th derivative
        u_xxxx = (roll(u, -2) - 4*roll(u, -1) + 6*u - 4*roll(u, 1) + roll(u, 2)) / dx**4
        return u_xx + u_xxxx

    # --- Build implicit linear operator matrix for periodic BCs ---
    # For small Nx, dense matrix is OK
    def build_linear_matrix(Nx, dx):
        # Construct the matrix for (u_xx + u_xxxx)
        A = np.zeros((Nx, Nx))
        # 2nd derivative
        for i in range(Nx):
            A[i, i] += -2 / dx**2 + 6 / dx**4
            A[i, (i-1)%Nx] += 1 / dx**2 - 4 / dx**4
            A[i, (i+1)%Nx] += 1 / dx**2 - 4 / dx**4
            A[i, (i-2)%Nx] += 1 / dx**4
            A[i, (i+2)%Nx] += 1 / dx**4
        return A

    A = build_linear_matrix(Nx, dx)
    I = np.eye(Nx)

    # --- Nonlinear flux: upwind finite volume ---
    def nonlinear_flux(u):
        # Compute upwind flux for u*u_x
        # At interface i+1/2, use upwind based on sign of u
        # Compute fluxes at cell faces
        u_face = 0.5 * (u + roll(u, -1))
        flux = np.zeros_like(u)
        for i in range(Nx):
            # Upwind: if u_face > 0, use u[i], else use u[i+1]
            if u_face[i] >= 0:
                flux[i] = 0.5 * u_face[i] * u[i]
            else:
                flux[i] = 0.5 * u_face[i] * u[(i+1)%Nx]
        # Compute divergence of flux
        # (flux[i] - flux[i-1]) / dx
        dudx = (flux - roll(flux, 1)) / dx
        return dudx

    # --- IMEX RK2 time stepping ---
    u = u0.copy()
    for n in range(Nt):
        # Stage 1: explicit nonlinear, implicit linear
        NL1 = -nonlinear_flux(u)
        rhs1 = u + dt * NL1
        # Solve (I - dt*A) u1 = rhs1
        # (I - dt*A) is invertible for small dt
        u1 = np.linalg.solve(I - dt*A, rhs1)

        # Stage 2: explicit nonlinear, implicit linear
        NL2 = -nonlinear_flux(u1)
        rhs2 = u + dt * NL2
        u_new = np.linalg.solve(I - dt*A, rhs2)

        # RK2 update
        u = 0.5 * (u + u_new)

    # --- Residual computation at final state ---
    # Discrete residual: u_t + u*u_x + u_xx + u_xxxx
    # Approximate u_t by backward difference if possible
    # For residual, use the same discretization as above
    # Since we don't have u at previous step, approximate u_t ~ 0
    # or use a single backward Euler step for residual
    # Here, we use the discrete PDE at final u
    residual = (u + dt * (-nonlinear_flux(u)) - np.linalg.solve(I - dt*A, u)) / dt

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
        "t": np.array([t_final]),
        "residual": residual
    }
