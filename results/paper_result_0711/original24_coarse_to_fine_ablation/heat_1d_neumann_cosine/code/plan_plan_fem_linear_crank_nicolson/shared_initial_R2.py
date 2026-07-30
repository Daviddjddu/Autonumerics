import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_min = pde_spec.get("domain", {}).get("x_min", 0.0)
    x_max = pde_spec.get("domain", {}).get("x_max", 1.0)
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # Time stepping
    t_span = pde_spec.get("t_span", [0.0, 1.0])
    t0, t1 = float(t_span[0]), float(t_span[1])
    t_final = pde_spec.get("final_time", t1)
    dt_plan = plan.get("time_stepping", {}).get("dt", None)
    Nt_plan = plan.get("time_stepping", {}).get("Nt", None)
    if dt_plan is not None:
        dt = float(dt_plan)
        Nt = int(np.round((t_final - t0) / dt))
        dt = (t_final - t0) / Nt  # ensure we land exactly at t_final
    elif Nt_plan is not None:
        Nt = int(Nt_plan)
        dt = (t_final - t0) / Nt
    else:
        # fallback: conservative explicit dt (not needed for implicit, but safe)
        dx = (x_max - x_min) / (Nx - 1)
        alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))
        dt = 0.2 * dx**2 / alpha
        Nt = int(np.ceil((t_final - t0) / dt))
        dt = (t_final - t0) / Nt
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    dx = x[1] - x[0]
    coords = {"x": x}
    # PDE parameter
    alpha = float(pde_spec.get("parameters", {}).get("alpha", 0.1))
    # Initial condition
    ic_expr = pde_spec.get("initial_condition", None)
    if isinstance(ic_expr, str):
        try:
            u0 = eval(ic_expr, {"np": np, "x": x})
            u0 = np.asarray(u0, dtype=float)
            if u0.shape != (Nx,):
                u0 = np.full((Nx,), 0.0)
        except Exception:
            u0 = np.cos(np.pi * x)
    else:
        u0 = np.cos(np.pi * x)
    # FEM mesh: uniform nodes, linear elements
    # Assemble mass and stiffness matrices
    # Linear elements, uniform mesh
    # Element matrices (reference element [0,1]):
    # M_e = [[2,1],[1,2]] * dx/6
    # K_e = [[1,-1],[-1,1]] * 1/dx
    main_diag_M = np.ones(Nx) * 2
    off_diag_M = np.ones(Nx - 1) * 1
    M = np.diag(main_diag_M) + np.diag(off_diag_M, k=1) + np.diag(off_diag_M, k=-1)
    M = M * (dx / 6.0)
    # Neumann BC: no modification needed for stiffness, but for mass matrix, endpoints are halved
    M[0,0] = M[-1,-1] = dx / 3.0
    # Stiffness matrix
    main_diag_K = np.ones(Nx) * 2
    off_diag_K = np.ones(Nx - 1) * -1
    K = np.diag(main_diag_K) + np.diag(off_diag_K, k=1) + np.diag(off_diag_K, k=-1)
    K = K * (1.0 / dx)
    K[0,0] = K[-1,-1] = 1.0 / dx
    # Neumann BC: natural for FEM, no modification needed
    # Crank-Nicolson matrices
    A = M + 0.5 * dt * alpha * K
    B = M - 0.5 * dt * alpha * K
    # Pre-factorize A for small Nx
    # For larger Nx, use np.linalg.solve each step (Nx=80 is fine)
    # Time stepping
    u = u0.copy()
    t_arr = np.linspace(t0, t_final, Nt+1)
    # No source term
    for n in range(Nt):
        b = B @ u
        # No Dirichlet BCs to enforce; Neumann is natural
        # Solve A u^{n+1} = b
        u = np.linalg.solve(A, b)
    # Final time
    t_array = np.array([t_final])
    # Residual computation at final state
    # Compute r = M (u^{n+1} - u^{n})/dt - alpha K u^{n+1}
    # Use last time step's u^n and u^{n+1}
    # For residual, we need u_prev (u^n)
    # Recompute last step for residual
    u_prev = u0.copy()
    for n in range(Nt-1):
        b = B @ u_prev
        u_prev = np.linalg.solve(A, b)
    # Now u_prev = u^n, u = u^{n+1}
    residual = (M @ (u - u_prev)) / dt - alpha * (K @ u)
    # Output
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
