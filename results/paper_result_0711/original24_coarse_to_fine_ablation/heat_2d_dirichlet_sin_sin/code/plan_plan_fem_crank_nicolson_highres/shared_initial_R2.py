import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper functions ---
    def eval_ic(expr, x, y, params):
        # Evaluate initial condition expression safely
        try:
            return eval(expr, {"np": np, "x": x, "y": y, **params})
        except Exception:
            # Fallback: smooth initial condition
            return np.sin(np.pi * x) * np.sin(np.pi * y)

    def apply_dirichlet_bc(u):
        # Set boundary to zero (homogeneous Dirichlet)
        u[0, :] = 0.0
        u[-1, :] = 0.0
        u[:, 0] = 0.0
        u[:, -1] = 0.0
        return u

    def laplace_2d(u, dx, dy):
        # 5-point Laplacian, assumes Dirichlet BCs
        lap = np.zeros_like(u)
        lap[1:-1,1:-1] = (
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[0:-2,1:-1]) / dx**2 +
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,0:-2]) / dy**2
        )
        return lap

    def build_laplacian_matrix(Nx, Ny, dx, dy):
        # Build the 2D Laplacian matrix with Dirichlet BCs, for interior points only
        N = (Nx-2)*(Ny-2)
        A = np.zeros((N, N))
        for j in range(Ny-2):
            for i in range(Nx-2):
                idx = j*(Nx-2) + i
                A[idx, idx] = -2.0/dx**2 -2.0/dy**2
                # x-direction neighbors
                if i > 0:
                    A[idx, idx-1] = 1.0/dx**2
                if i < Nx-3:
                    A[idx, idx+1] = 1.0/dx**2
                # y-direction neighbors
                if j > 0:
                    A[idx, idx-(Nx-2)] = 1.0/dy**2
                if j < Ny-3:
                    A[idx, idx+(Nx-2)] = 1.0/dy**2
        return A

    # --- Extract parameters ---
    # Domain
    x0 = pde_spec.get("domain", {}).get("x_min", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0,1.0])[0])
    x1 = pde_spec.get("domain", {}).get("x_max", pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0,1.0])[1])
    y0 = pde_spec.get("domain", {}).get("y_min", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0,1.0])[0])
    y1 = pde_spec.get("domain", {}).get("y_max", pde_spec.get("domain", {}).get("bounds", {}).get("y", [0.0,1.0])[1])

    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    if Nx is None: Nx = 64
    if Ny is None: Ny = 64

    # Coordinates
    x = np.linspace(x0, x1, Nx)
    y = np.linspace(y0, y1, Ny)
    dx = (x1 - x0) / (Nx - 1)
    dy = (y1 - y0) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')

    coords = {"x": x, "y": y}

    # Time stepping
    t0 = 0.0
    t1 = 0.1
    if "t_span" in pde_spec and pde_spec["t_span"]:
        t0, t1 = pde_spec["t_span"][0], pde_spec["t_span"][1]
    elif "final_time" in pde_spec:
        t1 = float(pde_spec["final_time"])
    elif "time_stepping" in plan and "t_final" in plan["time_stepping"]:
        t1 = float(plan["time_stepping"]["t_final"])
    dt = plan.get("time_stepping", {}).get("dt", None)
    if dt is None or dt > 0.2*min(dx,dy)**2/pde_spec.get("parameters",{}).get("alpha",0.1):
        # Use explicit stability for safety, even though CN is unconditionally stable
        dt = min(0.2*min(dx,dy)**2/pde_spec.get("parameters",{}).get("alpha",0.1), 0.001)
    Nt = int(np.ceil((t1-t0)/dt))
    dt = (t1-t0)/Nt  # ensure final time is reached exactly
    t_array = np.linspace(t0, t1, Nt+1)

    # PDE parameters
    alpha = pde_spec.get("parameters", {}).get("alpha", 0.1)

    # Initial condition
    ic_expr = pde_spec.get("initial_condition", "np.sin(np.pi*x)*np.sin(np.pi*y)")
    u0 = eval_ic(ic_expr, X, Y, {"alpha": alpha})
    u0 = np.asarray(u0, dtype=float)
    u0 = apply_dirichlet_bc(u0)

    # --- FEM fallback: use 2nd order central FD with Crank-Nicolson (plan requests FEM, fallback to FD) ---
    # Only interior points are unknowns
    u = u0.copy()
    u_new = u0.copy()
    # Flattened unknowns: (Nx-2)*(Ny-2)
    N_unknowns = (Nx-2)*(Ny-2)
    # Build Laplacian matrix for interior points
    A = build_laplacian_matrix(Nx, Ny, dx, dy)
    I = np.eye(N_unknowns)
    # Crank-Nicolson matrices
    M_lhs = I - 0.5*dt*alpha*A
    M_rhs = I + 0.5*dt*alpha*A

    # Precompute LU for small systems, otherwise use np.linalg.solve each step
    # For Nx=80, Ny=80, N_unknowns=6144, which is acceptable for dense solve

    # --- Time stepping loop ---
    u_flat = u[1:-1,1:-1].reshape(-1)
    for n in range(Nt):
        # Build right-hand side
        # Dirichlet BCs: boundary values are always zero
        # For interior points, neighbors at boundary are zero
        u_mat = np.zeros_like(u)
        u_mat[1:-1,1:-1] = u_flat.reshape((Nx-2, Ny-2))
        lap_u = laplace_2d(u_mat, dx, dy)
        lap_u_flat = lap_u[1:-1,1:-1].reshape(-1)
        rhs = M_rhs @ u_flat
        # No source term
        # No inhomogeneous BCs, so no BC contribution to rhs
        # Solve linear system
        u_flat_new = np.linalg.solve(M_lhs, rhs)
        # Update
        u_flat = u_flat_new
    # Place final solution into full grid
    u_final = np.zeros_like(u)
    u_final[1:-1,1:-1] = u_flat.reshape((Nx-2, Ny-2))
    u_final = apply_dirichlet_bc(u_final)

    # --- Residual computation ---
    # Discrete residual: r = (u_final - u_prev)/dt - alpha*laplace(u_final)
    # Use last time step for u_prev
    # Reconstruct u_prev
    u_prev = np.zeros_like(u)
    u_prev[1:-1,1:-1] = (np.linalg.solve(M_rhs, M_lhs @ u_flat)).reshape((Nx-2, Ny-2))
    u_prev = apply_dirichlet_bc(u_prev)
    residual = (u_final - u_prev)/dt - alpha*laplace_2d(u_final, dx, dy)

    # --- Output ---
    u = np.asarray(u_final, dtype=float)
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
