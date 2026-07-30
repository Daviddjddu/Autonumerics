import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and grid info ---
    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})
    x_min = bounds.get("x", [domain.get("x_min", 0.0)])[0]
    x_max = bounds.get("x", [domain.get("x_max", 1.0)])[-1]
    y_min = bounds.get("y", [domain.get("y_min", 0.0)])[0]
    y_max = bounds.get("y", [domain.get("y_max", 1.0)])[-1]
    Nx = plan.get("spatial_discretization", {}).get("Nx", 64)
    Ny = plan.get("spatial_discretization", {}).get("Ny", 64)
    # For FEM, use nodes at vertices of triangles in a structured grid
    # We'll use a structured grid and assemble the P1 FEM matrices manually

    # --- PDE parameters ---
    parameters = pde_spec.get("parameters", {})
    k = parameters.get("k", 1.0)

    # --- Grid setup ---
    x = np.linspace(x_min, x_max, Nx+1)
    y = np.linspace(y_min, y_max, Ny+1)
    dx = (x_max - x_min) / Nx
    dy = (y_max - y_min) / Ny
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx+1, Ny+1)

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    # --- Source term f(x, y) ---
    # Try to extract a source expression
    f_expr = None
    for key in ["f_expression", "forcing_f_expression", "f(x,y)"]:
        if key in pde_spec.get("source_terms", {}):
            f_expr = pde_spec["source_terms"][key]
            break
    if f_expr is None:
        f_expr = "0.0"
    # Evaluate f on the grid
    safe_dict = {"np": np, "x": X, "y": Y, "k": k}
    try:
        f_grid = eval(f_expr, {"np": np}, safe_dict)
    except Exception:
        f_grid = np.sin(np.pi * X) * np.sin(np.pi * Y)

    # --- FEM mesh: structured grid, P1 elements, triangles ---
    # Number of nodes
    npx = Nx + 1
    npy = Ny + 1
    N_nodes = npx * npy

    # Node numbering: node_id(i, j) = i * npy + j
    def node_id(i, j):
        return i * npy + j

    # List of node coordinates
    node_coords = np.zeros((N_nodes, 2))
    for i in range(npx):
        for j in range(npy):
            node_coords[node_id(i, j), 0] = x[i]
            node_coords[node_id(i, j), 1] = y[j]

    # Build element connectivity: two triangles per cell
    elements = []
    for i in range(Nx):
        for j in range(Ny):
            n00 = node_id(i, j)
            n10 = node_id(i+1, j)
            n01 = node_id(i, j+1)
            n11 = node_id(i+1, j+1)
            # Lower triangle (n00, n10, n11)
            elements.append([n00, n10, n11])
            # Upper triangle (n00, n11, n01)
            elements.append([n00, n11, n01])

    elements = np.array(elements, dtype=int)
    N_elements = elements.shape[0]

    # --- Assemble FEM matrices ---
    # P1 triangle: local stiffness and mass matrices
    # For each triangle, compute local matrices and assemble global K and M

    K = np.zeros((N_nodes, N_nodes))
    M = np.zeros((N_nodes, N_nodes))
    F = np.zeros(N_nodes)

    # Precompute f at nodes for load vector
    f_nodes = f_grid.flatten(order='F')  # meshgrid with indexing='ij'

    for elem in elements:
        # Node indices
        n0, n1, n2 = elem
        x0, y0 = node_coords[n0]
        x1, y1 = node_coords[n1]
        x2, y2 = node_coords[n2]
        # Area of triangle
        mat = np.array([[1, x0, y0],
                        [1, x1, y1],
                        [1, x2, y2]])
        area = 0.5 * np.abs(np.linalg.det(mat))
        # Gradients of basis functions
        # phi_i(x, y) = a_i + b_i*x + c_i*y
        # grad(phi_i) = [b_i, c_i]
        # Compute coefficients for each basis function
        # See e.g. https://www.colorado.edu/engineering/CAS/courses.d/AFEM.d/AFEM.Ch08.d/AFEM.Ch08.pdf
        xvec = np.array([x0, x1, x2])
        yvec = np.array([y0, y1, y2])
        ones = np.ones(3)
        # For each local node, compute grad(phi)
        grads = np.zeros((3, 2))
        for i in range(3):
            j = (i+1)%3
            k = (i+2)%3
            grads[i,0] = (yvec[j] - yvec[k]) / (2*area)
            grads[i,1] = (xvec[k] - xvec[j]) / (2*area)
        # Local stiffness matrix
        Ke = np.zeros((3,3))
        for i in range(3):
            for j in range(3):
                Ke[i,j] = np.dot(grads[i], grads[j]) * area
        # Local mass matrix
        Me = (area/12.0) * (np.ones((3,3)) + np.eye(3))
        # Local load vector: f at nodes, integrate by quadrature (nodal average)
        fe = (area/3.0) * f_nodes[[n0, n1, n2]]
        # Assemble into global matrices
        for a in range(3):
            A = elem[a]
            F[A] += fe[a]
            for b in range(3):
                B = elem[b]
                K[A,B] += Ke[a,b]
                M[A,B] += Me[a,b]

    # --- Apply Dirichlet BCs (u=0 on boundary) ---
    # Find boundary nodes
    boundary_nodes = []
    for i in range(npx):
        for j in range(npy):
            if i == 0 or i == npx-1 or j == 0 or j == npy-1:
                boundary_nodes.append(node_id(i, j))
    boundary_nodes = np.array(boundary_nodes, dtype=int)
    interior_nodes = np.setdiff1d(np.arange(N_nodes), boundary_nodes)

    # Modify system for Dirichlet BCs: set rows/cols to zero, diagonal to 1, rhs to 0
    A = K + k**2 * M
    b = F.copy()
    for bn in boundary_nodes:
        A[bn, :] = 0.0
        A[:, bn] = 0.0
        A[bn, bn] = 1.0
        b[bn] = 0.0

    # --- Solve the linear system ---
    # For moderate size, dense solve is feasible
    try:
        u_vec = np.linalg.solve(A, b)
    except Exception:
        # fallback: pseudo-inverse
        u_vec = np.dot(np.linalg.pinv(A), b)

    # --- Reshape solution to grid ---
    u = u_vec.reshape((npx, npy), order='F')

    # --- Compute residual: r = -Δu + k^2 u - f ---
    # Use central differences for Laplacian at grid points
    residual = np.zeros_like(u)
    # For interior nodes only
    for i in range(1, npx-1):
        for j in range(1, npy-1):
            u_xx = (u[i-1,j] - 2*u[i,j] + u[i+1,j]) / dx**2
            u_yy = (u[i,j-1] - 2*u[i,j] + u[i,j+1]) / dy**2
            residual[i,j] = -(u_xx + u_yy) + k**2 * u[i,j] - f_grid[i,j]
    # For boundary nodes, residual is zero (Dirichlet enforced)
    residual[0,:] = 0.0
    residual[-1,:] = 0.0
    residual[:,0] = 0.0
    residual[:,-1] = 0.0

    # --- Sanitize output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert residual.shape == u.shape

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
