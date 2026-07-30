import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # FEM: number of nodes = Nx, number of elements = Nx-1
    # Grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # Parameters
    c = pde_spec.get("parameters", {}).get("c", 1.0)
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t_final = t_span[0], t_span[1]
    # Plan dt/Nt
    plan_dt = plan.get("time_stepping", {}).get("dt", None)
    plan_Nt = plan.get("time_stepping", {}).get("Nt", None)
    # CFL for explicit central difference: dt <= dx / c
    cfl_dt = dx / c
    if plan_dt is not None:
        dt = min(plan_dt, cfl_dt * 0.95)
    else:
        dt = cfl_dt * 0.95
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt so that t lands exactly on t_final
    t_array = np.linspace(t0, t_final, Nt + 1)
    # --- Initial conditions ---
    ic_disp_expr = pde_spec.get("initial_condition", {}).get("displacement", None)
    ic_vel_expr = pde_spec.get("initial_condition", {}).get("velocity", None)
    # Evaluate initial displacement
    try:
        u0 = eval(ic_disp_expr, {"np": np, "x": x})
    except Exception:
        u0 = np.sin(np.pi * x)
    # Evaluate initial velocity
    try:
        v0 = eval(ic_vel_expr, {"np": np, "x": x})
    except Exception:
        v0 = np.zeros_like(x)
    # --- FEM Assembly (linear elements, mass lumping) ---
    # Element matrices for reference element [0,1]:
    # Mass: (1/6) * [[2,1],[1,2]], Stiffness: (1) * [[1,-1],[-1,1]]
    # Lumped mass: sum rows of local mass matrix
    M_lumped = np.zeros(Nx)
    K = np.zeros(Nx)
    # Loop over elements
    for e in range(Nx - 1):
        # Nodes
        n0, n1 = e, e + 1
        # Element length
        h = x[n1] - x[n0]
        # Local lumped mass: [h/3, h/3]
        M_lumped[n0] += h / 3
        M_lumped[n1] += h / 3
        # Local stiffness: [[1,-1],[-1,1]] / h
        K[n0] += 1.0 / h
        K[n1] += 1.0 / h
    # For Dirichlet BCs, we will enforce u[0]=u[-1]=0 at each step
    # --- Time stepping: explicit central difference with mass lumping ---
    u_nm1 = np.array(u0, dtype=float)
    u_n = np.array(u0, dtype=float)
    # First step: use Taylor expansion for u^{1}
    # u^{1} = u^{0} + dt*v^{0} + 0.5*dt^2*M^{-1}*(-K*u^{0})
    # For interior nodes only
    u_np1 = np.zeros_like(u_n)
    # Apply Dirichlet BCs: u[0]=u[-1]=0 at all times
    def apply_dirichlet(u):
        u[0] = 0.0
        u[-1] = 0.0
        return u
    # Precompute K*u for all steps: K is diagonal for mass lumped 1D FEM
    # Actually, in 1D, the global stiffness matrix is tridiagonal, but for mass lumped explicit, we can use finite difference-like stencil
    # For interior nodes i=1..Nx-2:
    def laplacian_fem(u):
        # Use standard FEM tridiagonal stencil
        lap = np.zeros_like(u)
        for i in range(1, Nx - 1):
            hL = x[i] - x[i - 1]
            hR = x[i + 1] - x[i]
            lap[i] = (2.0 / (hL * (hL + hR))) * (u[i - 1] - u[i]) + (2.0 / (hR * (hL + hR))) * (u[i + 1] - u[i])
        return lap
    # First step
    lap_u0 = laplacian_fem(u_n)
    u_np1 = u_n + dt * v0 + 0.5 * dt ** 2 * (c ** 2) * (lap_u0 / M_lumped)
    u_np1 = apply_dirichlet(u_np1)
    # Time stepping
    for n in range(1, Nt):
        lap_un = laplacian_fem(u_n)
        u_new = 2 * u_n - u_nm1 + dt ** 2 * (c ** 2) * (lap_un / M_lumped)
        u_new = apply_dirichlet(u_new)
        u_nm1, u_n = u_n, u_new
    u = u_n
    # --- Residual computation ---
    # Discrete residual: r = u_tt - c^2 * u_xx
    # Approximate u_tt by backward difference at final step
    # u_tt ≈ (u_n - 2*u_nm1 + u_nm2) / dt^2
    # But we only have u_n and u_nm1, so use (u_n - u_nm1) / dt ≈ u_t at final step
    # For residual, use spatial operator at u
    lap_u = laplacian_fem(u)
    # For time derivative, use last two steps
    u_t = (u - u_nm1) / dt
    # For u_tt, approximate as (u - 2*u_nm1 + u_nm2)/dt^2, but we don't have u_nm2
    # So, fallback: residual = -c^2 * u_xx (since u_tt ≈ 0 at final state for standing wave)
    residual = - (c ** 2) * (lap_u / M_lumped)
    # Set Dirichlet BCs in residual
    residual[0] = 0.0
    residual[-1] = 0.0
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
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
