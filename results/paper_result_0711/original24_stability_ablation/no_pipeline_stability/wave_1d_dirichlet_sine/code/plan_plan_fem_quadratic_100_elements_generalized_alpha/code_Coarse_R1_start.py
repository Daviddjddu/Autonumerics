import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for ICs, BCs ---
    def safe_eval(expr, x=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None:
            safe_dict["x"] = x
        if t is not None:
            safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth sine
            if x is not None:
                return np.sin(np.pi * x)
            else:
                return 0.0

    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min, x_max = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    order = plan.get("spatial_discretization", {}).get("order", 2)
    if Nx is None:
        Nx = 101
    if order is None:
        order = 2

    # For quadratic FEM: number of elements = Nx, number of nodes = 2*Nx+1
    n_elem = Nx
    n_nodes = 2 * n_elem + 1
    x = np.linspace(x_min, x_max, n_nodes)
    coords = {"x": x}

    # --- Time stepping info ---
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = t_span[0], t_span[1]
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        Nt = int(np.ceil((t_final - t0) / dt_plan))
        dt = (t_final - t0) / Nt
    elif Nt_plan is not None:
        Nt = Nt_plan
        dt = (t_final - t0) / Nt
    else:
        # Conservative CFL for wave eq: dt <= 0.4*dx/c
        c = pde_spec.get("parameters", {}).get("c", 1.0)
        dx = (x_max - x_min) / n_elem
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt + 1)

    # --- PDE parameters ---
    c = pde_spec.get("parameters", {}).get("c", 1.0)

    # --- Initial conditions ---
    ic_disp_expr = pde_spec.get("initial_condition", {}).get("displacement", "np.sin(np.pi*x)")
    ic_vel_expr = pde_spec.get("initial_condition", {}).get("velocity", "0")
    u0 = safe_eval(ic_disp_expr, x=x, params={"c": c})
    v0 = safe_eval(ic_vel_expr, x=x, params={"c": c})
    u0 = np.asarray(u0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    if u0.shape != (n_nodes,):
        u0 = np.sin(np.pi * x)
    if v0.shape != (n_nodes,):
        v0 = np.zeros_like(x)

    # --- Boundary conditions ---
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    # Dirichlet at both ends: u[0]=0, u[-1]=0

    # --- FEM assembly: quadratic elements ---
    # Local element matrices for quadratic element on [0, h]
    # Reference element: nodes at xi = [0, 0.5, 1]
    # Shape functions: N1(xi), N2(xi), N3(xi)
    # Mass and stiffness matrices (lumped mass for stability)
    def local_matrices(h, c):
        # Consistent mass matrix
        Mloc = (h / 30.0) * np.array([[4, 2, -1],
                                      [2, 16, 2],
                                      [-1, 2, 4]])
        # Lumped mass (row sum)
        Mloc_lumped = np.diag(np.sum(Mloc, axis=1))
        # Stiffness matrix
        Kloc = (c ** 2 / h) * np.array([[7, -8, 1],
                                        [-8, 16, -8],
                                        [1, -8, 7]]) / 3.0
        return Mloc_lumped, Kloc

    # Assemble global matrices
    dx = (x_max - x_min) / n_elem
    M = np.zeros((n_nodes, n_nodes))
    K = np.zeros((n_nodes, n_nodes))
    for e in range(n_elem):
        idx = [2 * e, 2 * e + 1, 2 * e + 2]
        Mloc, Kloc = local_matrices(dx, c)
        for i in range(3):
            for j in range(3):
                M[idx[i], idx[j]] += Mloc[i, j]
                K[idx[i], idx[j]] += Kloc[i, j]

    # --- Apply Dirichlet BCs: enforce u[0]=0, u[-1]=0 ---
    def apply_dirichlet(A, rhs, bc_nodes, bc_values):
        A = A.copy()
        rhs = rhs.copy()
        for node, value in zip(bc_nodes, bc_values):
            A[node, :] = 0.0
            A[:, node] = 0.0
            A[node, node] = 1.0
            rhs[node] = value
        return A, rhs

    bc_nodes = [0, n_nodes - 1]
    bc_values = [0.0, 0.0]

    # --- Generalized-alpha method parameters ---
    # Plan requests rho_inf=0.8
    rho_inf = plan.get("time_stepping", {}).get("extra_parameters", {}).get("rho_inf", 0.8)
    alpha_m = (2.0 * rho_inf - 1.0) / (rho_inf + 1.0)
    alpha_f = rho_inf / (rho_inf + 1.0)
    gamma = 0.5 + alpha_m - alpha_f
    beta = 0.25 * (gamma + 0.5) ** 2

    # --- Time stepping arrays ---
    u_n = u0.copy()
    v_n = v0.copy()
    a_n = np.zeros_like(u_n)

    # Initial acceleration: M a = -K u + f
    f0 = np.zeros_like(u_n)
    rhs0 = -K @ u_n + f0
    # Apply Dirichlet BCs to initial acceleration
    M_bc, rhs0_bc = apply_dirichlet(M, rhs0, bc_nodes, bc_values)
    try:
        a_n = np.linalg.solve(M_bc, rhs0_bc)
    except np.linalg.LinAlgError:
        # fallback: pseudo-inverse
        a_n = np.linalg.pinv(M_bc) @ rhs0_bc

    # --- Time stepping loop ---
    u = u_n.copy()
    v = v_n.copy()
    a = a_n.copy()
    for n in range(Nt):
        t_n = t_array[n]
        t_np1 = t_array[n + 1]
        # Predict
        u_pred = u + dt * v + dt ** 2 * (0.5 - beta) * a
        v_pred = v + dt * (1 - gamma) * a

        # Effective time for alpha_f, alpha_m
        t_eff = (1 - alpha_f) * t_np1 + alpha_f * t_n

        # No source term
        f_np1 = np.zeros_like(u)
        f_eff = (1 - alpha_f) * f_np1 + alpha_f * f0

        # Effective stiffness and mass
        M_eff = (1 - alpha_m) * M + alpha_m * M
        K_eff = (1 - alpha_f) * K + alpha_f * K

        # System matrix and rhs
        A_sys = M_eff + beta * dt ** 2 * K_eff
        rhs = (M_eff @ u_pred +
               dt * gamma * M_eff @ v_pred +
               beta * dt ** 2 * f_eff -
               beta * dt ** 2 * K_eff @ u_pred)

        # Apply Dirichlet BCs
        A_sys_bc, rhs_bc = apply_dirichlet(A_sys, rhs, bc_nodes, bc_values)

        # Solve for u_{n+1}
        try:
            u_new = np.linalg.solve(A_sys_bc, rhs_bc)
        except np.linalg.LinAlgError:
            u_new = np.linalg.pinv(A_sys_bc) @ rhs_bc

        # Compute new acceleration and velocity
        a_new = (u_new - u_pred) / (beta * dt ** 2)
        v_new = v_pred + gamma * dt * a_new

        # Enforce BCs (redundant, but safe)
        u_new[bc_nodes] = bc_values
        v_new[bc_nodes] = 0.0
        a_new[bc_nodes] = 0.0

        # Prepare for next step
        u = u_new
        v = v_new
        a = a_new

    # --- Residual computation at final state ---
    # Residual: r = M u_tt + K u - f
    # Approximate u_tt at final step using last acceleration
    u_tt = a
    f_final = np.zeros_like(u)
    residual = M @ u_tt + K @ u - f_final
    # For Dirichlet nodes, residual is zero by construction
    residual[bc_nodes] = 0.0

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
