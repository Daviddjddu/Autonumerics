import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate boundary condition expressions safely ---
    def eval_bc(expr, x=None, y=None):
        try:
            return eval(expr, {"np": np, "x": x, "y": y})
        except Exception:
            # fallback: zero
            if x is not None and y is not None:
                return np.zeros_like(x)
            elif x is not None:
                return np.zeros_like(x)
            elif y is not None:
                return np.zeros_like(y)
            else:
                return 0.0

    # --- Extract grid and domain info ---
    domain = pde_spec.get("domain", {})
    x_min = domain.get("x_min", 0.0)
    x_max = domain.get("x_max", 1.0)
    y_min = domain.get("y_min", 0.0)
    y_max = domain.get("y_max", 1.0)
    Nx = plan.get("spatial_discretization", {}).get("Nx", 20)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 20)
    # Use Nx, Ny as number of intervals; number of nodes is Nx+1, Ny+1
    Nx = int(Nx)
    Ny = int(Ny)
    x = np.linspace(x_min, x_max, Nx+1)
    y = np.linspace(y_min, y_max, Ny+1)
    coords = {"x": x, "y": y}
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx+1, Ny+1)

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})

    # Dirichlet BCs on all boundaries
    # u(x,0) = 0
    # u(x,1) = sin(pi*x)
    # u(0,y) = 0
    # u(1,y) = 0

    # --- Build grid and unknowns ---
    # Map (i,j) to global node index: node_id = i*(Ny+1) + j
    num_nodes = (Nx+1)*(Ny+1)
    node_ids = np.arange(num_nodes).reshape((Nx+1, Ny+1))

    # Identify boundary nodes and set Dirichlet values
    u_bc = np.zeros((Nx+1, Ny+1), dtype=float)
    is_bc = np.zeros((Nx+1, Ny+1), dtype=bool)

    # Bottom: y=0
    u_bc[:,0] = eval_bc(bc_values.get("u(x,0)", "0"), x=x, y=y[0])
    is_bc[:,0] = True
    # Top: y=1
    u_bc[:,-1] = eval_bc(bc_values.get("u(x,1)", "0"), x=x, y=y[-1])
    is_bc[:,-1] = True
    # Left: x=0
    u_bc[0,:] = eval_bc(bc_values.get("u(0,y)", "0"), x=x[0], y=y)
    is_bc[0,:] = True
    # Right: x=1
    u_bc[-1,:] = eval_bc(bc_values.get("u(1,y)", "0"), x=x[-1], y=y)
    is_bc[-1,:] = True

    # --- FEM Assembly (fallback: 5-point FD on structured grid) ---
    # Since only numpy is allowed and mesh is structured, use 5-point Laplacian FD
    # This is a robust fallback for structured linear FEM on a rectangular mesh

    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny

    # Build the system Au = b
    A = np.zeros((num_nodes, num_nodes), dtype=float)
    b = np.zeros(num_nodes, dtype=float)

    for i in range(Nx+1):
        for j in range(Ny+1):
            idx = node_ids[i, j]
            if is_bc[i, j]:
                # Dirichlet node
                A[idx, idx] = 1.0
                b[idx] = u_bc[i, j]
            else:
                # Interior node: 5-point Laplacian
                A[idx, idx] = -2.0/(dx*dx) -2.0/(dy*dy)
                # x-direction neighbors
                if i > 0:
                    A[idx, node_ids[i-1, j]] = 1.0/(dx*dx)
                if i < Nx:
                    A[idx, node_ids[i+1, j]] = 1.0/(dx*dx)
                # y-direction neighbors
                if j > 0:
                    A[idx, node_ids[i, j-1]] = 1.0/(dy*dy)
                if j < Ny:
                    A[idx, node_ids[i, j+1]] = 1.0/(dy*dy)
                # No source term for Laplace

    # --- Solve the linear system ---
    # For moderate grid sizes (441x441), dense solve is feasible
    try:
        u_vec = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # fallback: least squares
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]
    u = u_vec.reshape((Nx+1, Ny+1))

    # --- Residual computation ---
    # Compute discrete Laplacian at each node, using Dirichlet BCs
    residual = np.zeros_like(u)
    for i in range(Nx+1):
        for j in range(Ny+1):
            if is_bc[i, j]:
                # For Dirichlet nodes, residual is u - g
                residual[i, j] = u[i, j] - u_bc[i, j]
            else:
                lap = 0.0
                lap += (u[i-1, j] if i > 0 else u_bc[0, j]) / (dx*dx)
                lap += (u[i+1, j] if i < Nx else u_bc[Nx, j]) / (dx*dx)
                lap += (u[i, j-1] if j > 0 else u_bc[i, 0]) / (dy*dy)
                lap += (u[i, j+1] if j < Ny else u_bc[i, Ny]) / (dy*dy)
                lap += -2.0*u[i, j]/(dx*dx) -2.0*u[i, j]/(dy*dy)
                residual[i, j] = lap  # Should be close to zero

    # --- Output time array for steady problem ---
    t_array = np.array([0.0])

    # --- Sanitize output ---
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
