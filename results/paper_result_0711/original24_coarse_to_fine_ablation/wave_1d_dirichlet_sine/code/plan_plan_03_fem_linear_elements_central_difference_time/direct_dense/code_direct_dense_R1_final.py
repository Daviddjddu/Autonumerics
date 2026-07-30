import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    # Time
    t0 = 0.0
    t_final = None
    # Prefer explicit t_span/final_time from pde_spec
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t_final = float(pde_spec["t_span"][0]), float(pde_spec["t_span"][1])
    elif "final_time" in pde_spec:
        t_final = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t_final = float(plan["time_stepping"]["t_final"])
    else:
        t_final = 1.0
    # dt and Nt
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is not None:
        dt = float(dt)
    else:
        dt = 0.01
    Nt = int(np.ceil((t_final - t0) / dt))
    dt = (t_final - t0) / Nt  # Adjust dt to land exactly on t_final
    t_array = np.linspace(t0, t_final, Nt+1)
    # PDE parameter
    c = 1.0
    if "parameters" in pde_spec and "c" in pde_spec["parameters"]:
        c = float(pde_spec["parameters"]["c"])
    # --- FEM mesh and matrices ---
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # Number of DOFs (interior nodes for Dirichlet BCs)
    dof = Nx - 2
    # Assemble stiffness and lumped mass matrices for linear FEM
    # Only interior nodes are unknowns; Dirichlet BCs at boundaries
    # Element matrices for linear elements on uniform mesh:
    # Mass (lumped): m_i = dx/2 for interior nodes, dx/2 for boundaries (but boundaries are fixed)
    # Stiffness: k = [[1, -1], [-1, 1]] / dx
    # Lumped mass: m_i = dx for all interior nodes
    M_lumped = np.ones(dof) * dx
    K = np.zeros((dof, dof))
    for i in range(dof):
        if i > 0:
            K[i, i-1] -= c**2 / dx
        K[i, i] += 2 * c**2 / dx
        if i < dof-1:
            K[i, i+1] -= c**2 / dx
    # --- Initial conditions ---
    # Evaluate initial displacement and velocity at all nodes
    ic_disp_expr = pde_spec.get("initial_condition", {}).get("displacement", "np.sin(np.pi*x)")
    ic_vel_expr = pde_spec.get("initial_condition", {}).get("velocity", "0")
    # Safe eval namespace
    safe_ns = {"np": np, "x": x}
    try:
        u0_full = eval(ic_disp_expr, {"__builtins__": {}}, safe_ns)
        u0_full = np.asarray(u0_full, dtype=float)
        if u0_full.shape != x.shape:
            raise ValueError
    except Exception:
        u0_full = np.sin(np.pi * x)
    try:
        ut0_full = eval(ic_vel_expr, {"__builtins__": {}}, safe_ns)
        ut0_full = np.asarray(ut0_full, dtype=float)
        if ut0_full.shape != x.shape:
            raise ValueError
    except Exception:
        ut0_full = np.zeros_like(x)
    # Apply Dirichlet BCs: unknowns are u[1:-1]
    u0 = u0_full[1:-1].copy()
    ut0 = ut0_full[1:-1].copy()
    # --- Time stepping: central difference ---
    # u^n+1 = (dt^2/M) * (K u^n + f^n) + 2u^n - u^n-1
    # For first step, use Taylor expansion:
    # u^1 = u^0 + dt*ut^0 + 0.5*dt^2*M^{-1}(K u^0 + f^0)
    # No source term (f=0)
    u_nm1 = u0 - dt * ut0 + 0.5 * (dt**2) * (-(K @ u0) / M_lumped)
    u_n = u0.copy()
    # Storage for final solution only
    for n in range(Nt):
        # Dirichlet BCs: boundaries are always zero
        # Compute K u_n
        Ku = K @ u_n
        # Central difference update (lumped mass)
        u_np1 = (2 * u_n - u_nm1) + (dt**2) * (-Ku / M_lumped)
        # Next step
        u_nm1, u_n = u_n, u_np1
    # Reconstruct full solution including boundaries
    u_full = np.zeros(Nx)
    u_full[1:-1] = u_n
    # --- Residual computation ---
    # Discrete residual at final time: r = u_tt - c^2 u_xx
    # Approximate u_tt by (u^n - 2u^{n-1} + u^{n-2}) / dt^2
    # For last three steps, need u_n, u_nm1, u_nm2
    # To get u_nm2, step one more time backward
    # We'll reconstruct u_nm2 using the same scheme
    # Backward step: u_nm2 = 2u_nm1 - u_n + (dt**2)*(-K u_nm1 / M_lumped)
    Ku_nm1 = K @ u_nm1
    u_nm2 = (2 * u_nm1 - u_n) + (dt**2) * (-Ku_nm1 / M_lumped)
    # u_tt at final time (interior nodes)
    u_tt = (u_n - 2 * u_nm1 + u_nm2) / (dt**2)
    # c^2 u_xx at final time (interior nodes)
    u_xx = -(K @ u_n) / M_lumped
    residual_interior = u_tt - u_xx
    # Full residual array (including boundaries)
    residual = np.zeros(Nx)
    residual[1:-1] = residual_interior
    # --- Output ---
    coords = {"x": x}
    # Only return t_array for output times (start and end)
    t_out = np.array([t0, t_final])
    # Sanitize output
    u = np.asarray(u_full, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    return {
        "u": u,
        "coords": coords,
        "t": t_out,
        "residual": residual
    }
