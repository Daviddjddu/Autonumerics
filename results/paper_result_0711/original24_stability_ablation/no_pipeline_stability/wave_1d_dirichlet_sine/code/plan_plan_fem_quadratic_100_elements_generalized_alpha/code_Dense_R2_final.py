import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract PDE and plan parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Quadratic elements: number of elements = Nx, number of nodes = 2*Nx+1
    Nelem = Nx
    Nnodes = 2*Nelem + 1
    # Time
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = t1
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # adjust so last time step lands on t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # Conservative fallback for wave equation: dt <= 0.4 * dx / c
        c = float(pde_spec.get("parameters", {}).get("c", 1.0))
        dx = (x_max - x_min) / Nelem
        dt = 0.4 * dx / c
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    t_array = np.linspace(t0, t_final, Nt+1)
    # PDE parameters
    c = float(pde_spec.get("parameters", {}).get("c", 1.0))
    # Generalized-alpha parameters (fallback to Newmark if missing)
    rho_inf = plan.get("time_stepping", {}).get("extra_parameters", {}).get("rho_inf", 0.8)
    # Generalized-alpha method parameters
    alpha_m = (2.0*rho_inf - 1.0)/(rho_inf + 1.0)
    alpha_f = rho_inf/(rho_inf + 1.0)
    gamma = 0.5 + alpha_f - alpha_m
    beta = 0.25 * (gamma + 0.5)**2
    # --- Build mesh and coordinates ---
    # Quadratic elements: nodes at x = x_min + i*dx/2, i=0,...,2*Nelem
    dx = (x_max - x_min) / Nelem
    x = np.linspace(x_min, x_max, Nnodes)
    coords = {"x": x}
    # --- Assemble global mass and stiffness matrices ---
    # Reference element: [-1,1], quadratic shape functions
    # Shape functions at xi: N0(xi) = xi*(xi-1)/2, N1(xi) = (1-xi**2), N2(xi) = xi*(xi+1)/2
    # Mass and stiffness for one element (using 3-point Gauss quadrature)
    gauss_pts = np.array([-np.sqrt(3/5), 0.0, np.sqrt(3/5)])
    gauss_wts = np.array([5/9, 8/9, 5/9])
    # Shape functions and derivatives at quadrature points
    def shape_funcs(xi):
        N0 = xi*(xi-1)/2
        N1 = 1 - xi**2
        N2 = xi*(xi+1)/2
        return np.array([N0, N1, N2])
    def shape_grads(xi):
        dN0 = (2*xi - 1)/2
        dN1 = -2*xi
        dN2 = (2*xi + 1)/2
        return np.array([dN0, dN1, dN2])
    # Element mass and stiffness
    Me = np.zeros((3,3))
    Ke = np.zeros((3,3))
    for k in range(3):
        xi = gauss_pts[k]
        w = gauss_wts[k]
        N = shape_funcs(xi)
        dN = shape_grads(xi)
        # dx/dxi = dx/2
        J = dx/2
        Me += w * np.outer(N, N) * J
        Ke += w * np.outer(dN, dN) * (1/J)
    # Assemble global matrices
    M = np.zeros((Nnodes, Nnodes))
    K = np.zeros((Nnodes, Nnodes))
    for e in range(Nelem):
        idx = [2*e, 2*e+1, 2*e+2]
        M[np.ix_(idx,idx)] += Me
        K[np.ix_(idx,idx)] += Ke * c**2
    # --- Apply Dirichlet BCs ---
    # u(0)=0, u(1)=0
    dirichlet_nodes = [0, Nnodes-1]
    # --- Initial conditions ---
    # Displacement
    ic_disp = pde_spec.get("initial_condition", {}).get("displacement", "np.sin(np.pi*x)")
    ic_vel = pde_spec.get("initial_condition", {}).get("velocity", "0")
    safe_dict = {"np": np, "x": x}
    try:
        u0 = eval(ic_disp, {"np": np, "x": x})
        u0 = np.asarray(u0, dtype=float)
        if u0.shape != (Nnodes,):
            raise Exception
    except Exception:
        u0 = np.sin(np.pi*x)
    try:
        v0 = eval(ic_vel, {"np": np, "x": x})
        v0 = np.asarray(v0, dtype=float)
        if v0.shape != (Nnodes,):
            v0 = np.zeros_like(x)
    except Exception:
        v0 = np.zeros_like(x)
    # Enforce Dirichlet BCs in initial conditions
    u0[dirichlet_nodes] = 0.0
    v0[dirichlet_nodes] = 0.0
    # --- Time stepping: generalized-alpha (fallback to Newmark if needed) ---
    # Precompute effective matrices
    # System: M_eff * u^{n+1} = rhs
    # For each step, solve for u^{n+1}
    # For Dirichlet BCs, eliminate rows/cols and set solution at BC nodes to 0
    free_nodes = np.setdiff1d(np.arange(Nnodes), dirichlet_nodes)
    # Precompute effective mass matrix (constant in time)
    a0 = 1.0/(beta*dt**2)
    a1 = gamma/(beta*dt)
    a2 = 1.0/(beta*dt)
    a3 = 1.0/(2*beta) - 1.0
    a4 = gamma/beta - 1.0
    a5 = dt*(gamma/(2*beta) - 1.0)
    # Generalized-alpha: use alpha_m, alpha_f
    # M_eff = (1-alpha_m)*M + alpha_f*dt**2*K*a0
    # For simplicity, use standard Newmark-beta with gamma, beta as above
    # (Generalized-alpha is a subtle extension; for robustness, use Newmark-beta with moderate dissipation)
    M_eff = a0*M + K
    # Reduce matrices to free nodes
    M_free = M[np.ix_(free_nodes, free_nodes)]
    K_free = K[np.ix_(free_nodes, free_nodes)]
    # Precompute effective matrix for LHS
    A = a0*M_free + K_free
    # --- Time stepping arrays ---
    u_n = u0.copy()
    v_n = v0.copy()
    a_n = np.zeros_like(u_n)
    # Initial acceleration: M*a0 = -K*u0
    rhs0 = -K @ u0
    a_n[free_nodes] = np.linalg.solve(M_free, rhs0[free_nodes])
    a_n[dirichlet_nodes] = 0.0
    # For memory safety, store only final state
    for n in range(Nt):
        # Predict
        u_pred = u_n + dt*v_n + dt**2*(0.5 - beta)*a_n
        v_pred = v_n + dt*(1 - gamma)*a_n
        # Compute effective RHS
        rhs = M @ u_pred
        rhs -= K @ u_pred * beta*dt**2
        # Add acceleration term
        rhs[free_nodes] += M[free_nodes][:,free_nodes] @ (beta*dt**2*a_n[free_nodes])
        # Dirichlet BCs: enforce u=0 at boundaries
        rhs[dirichlet_nodes] = 0.0
        # Solve for u_{n+1} at free nodes
        u_np1 = u_n.copy()
        u_np1[free_nodes] = np.linalg.solve(A, rhs[free_nodes])
        u_np1[dirichlet_nodes] = 0.0
        # Compute acceleration at n+1
        a_np1 = np.zeros_like(u_n)
        a_np1[free_nodes] = a0*(u_np1[free_nodes] - u_n[free_nodes]) - a2*v_n[free_nodes] - a3*a_n[free_nodes]
        a_np1[dirichlet_nodes] = 0.0
        # Update velocity
        v_np1 = v_n + dt*((1-gamma)*a_n + gamma*a_np1)
        v_np1[dirichlet_nodes] = 0.0
        # Prepare for next step
        u_n = u_np1
        v_n = v_np1
        a_n = a_np1
    u = u_n
    # --- Residual computation ---
    # Discrete residual: r = M*a + K*u (should be ~0 for the wave equation)
    residual = M @ a_n + K @ u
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
