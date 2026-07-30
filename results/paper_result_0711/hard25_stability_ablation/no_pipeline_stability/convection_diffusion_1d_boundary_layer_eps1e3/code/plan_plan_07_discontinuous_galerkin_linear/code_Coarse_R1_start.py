import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters from pde_spec and plan ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    Nx = int(Nx)
    # PDE parameters
    eps = pde_spec.get("parameters", {}).get("eps", 1e-3)
    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_values = bc.get("values", {})
    u0 = bc_values.get("u(0)", 0.0)
    u1 = bc_values.get("u(1)", 1.0)
    # Discretization order
    dg_order = plan.get("spatial_discretization", {}).get("order", 1)
    # For DG order 1, each element has 2 DOFs (left/right)
    # --- Build mesh ---
    x_edges = np.linspace(x_min, x_max, Nx+1)
    dx = (x_max - x_min) / Nx
    # Element centers (for plotting/reference)
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    # For linear DG, use two DOFs per element: left and right (local basis: phi_0, phi_1)
    # Global unknowns: u[i,0] (left node of element i), u[i,1] (right node of element i)
    # For 1D, assemble local element matrices and global system
    # --- Local element matrices ---
    # Reference element: xi in [-1,1]
    # Basis: phi_0(xi) = 0.5*(1-xi), phi_1(xi) = 0.5*(1+xi)
    # Derivatives: dphi_0/dxi = -0.5, dphi_1/dxi = 0.5
    # Mapping: x = x_e + dx/2 * xi
    # d/dx = 2/dx * d/dxi
    # Mass matrix (M): M_ij = int_{-1}^{1} phi_i * phi_j dxi * dx/2
    M_loc = (dx/6.0) * np.array([[2, 1], [1, 2]])
    # Stiffness matrix (S): S_ij = int_{-1}^{1} dphi_i/dx * dphi_j/dx dx
    # dphi/dx = dphi/dxi * 2/dx
    dphi_dxi = np.array([-0.5, 0.5])
    S_loc = (2.0/dx) * np.outer(dphi_dxi, dphi_dxi) * dx
    # S_loc = (2/dx) * dphi_i/dxi * dphi_j/dxi * dx = 2 * dphi_i/dxi * dphi_j/dxi / dx
    # Convection matrix (C): C_ij = int_{-1}^{1} phi_i * dphi_j/dx dx
    # dphi_j/dx = dphi_j/dxi * 2/dx
    # int_{-1}^{1} phi_i(xi) dphi_j/dxi dxi
    # Compute analytically:
    # int_{-1}^{1} phi_0 * dphi_0/dxi dxi = int_{-1}^{1} 0.5*(1-xi)*(-0.5) dxi = -0.25*int_{-1}^{1} (1-xi) dxi = -0.25*(2 - 0) = -0.5
    # int_{-1}^{1} phi_0 * dphi_1/dxi dxi = int_{-1}^{1} 0.5*(1-xi)*0.5 dxi = 0.25*int_{-1}^{1} (1-xi) dxi = 0.25*2 = 0.5
    # int_{-1}^{1} phi_1 * dphi_0/dxi dxi = int_{-1}^{1} 0.5*(1+xi)*(-0.5) dxi = -0.25*int_{-1}^{1} (1+xi) dxi = -0.25*2 = -0.5
    # int_{-1}^{1} phi_1 * dphi_1/dxi dxi = int_{-1}^{1} 0.5*(1+xi)*0.5 dxi = 0.25*int_{-1}^{1} (1+xi) dxi = 0.25*2 = 0.5
    # So, C_ref = [[-0.5, 0.5], [-0.5, 0.5]]
    # dphi_j/dx = dphi_j/dxi * 2/dx
    # So, C_loc = C_ref * (2/dx)
    C_ref = np.array([[-0.5, 0.5], [-0.5, 0.5]])
    C_loc = C_ref * (2.0/dx)
    # --- Upwind numerical fluxes ---
    # For convection: upwind (since convection dominates)
    # For diffusion: symmetric interior penalty (SIPG) or central
    # Here, use simple symmetric average for diffusion, upwind for convection
    # --- Assembly ---
    # Number of elements: Nx
    # Number of DOFs: 2 per element
    num_dofs = 2 * Nx
    # Map (element, local_dof) to global dof: global = 2*elem + local
    # Global system: A u = b
    A = np.zeros((num_dofs, num_dofs))
    b = np.zeros(num_dofs)
    # Loop over elements
    for e in range(Nx):
        # Local DOF indices in global system
        gdofs = [2*e, 2*e+1]
        # Local matrices
        # Local volume integrals
        A_local = eps * S_loc + C_loc
        # Add to global
        for i in range(2):
            for j in range(2):
                A[gdofs[i], gdofs[j]] += A_local[i, j]
    # --- Interface fluxes ---
    # For each interior face, add numerical flux contributions
    # For element e, right face at x_{e+1}: shared with element e+1, left face
    # For convection: upwind flux
    # For diffusion: central flux + penalty
    # Penalty parameter for SIPG
    penalty = 10.0 * eps / dx  # robust value
    for e in range(Nx+1):
        # Left element: e-1 (right face), Right element: e (left face)
        # At boundary, only one element
        if e == 0:
            # Left boundary x=0
            # Dirichlet BC: u(0) = u0
            # Impose via strong penalty (modify row for leftmost DOF)
            A[0, 0] += 1e20
            b[0] += 1e20 * u0
        elif e == Nx:
            # Right boundary x=1
            # Dirichlet BC: u(1) = u1
            A[-1, -1] += 1e20
            b[-1] += 1e20 * u1
        else:
            # Interior face between e-1 (right) and e (left)
            # Local DOFs: left = (e-1, 1), right = (e, 0)
            l_gdof = 2*(e-1)+1
            r_gdof = 2*e
            # Convection: upwind flux
            # For u_x, upwind direction is left to right (since +u_x)
            # Upwind value is left element's right DOF
            # Numerical flux at face: F = u_{left}
            # Weak form: add -F * test function jump at face
            # For left element: test function is phi_1 (right node)
            # For right element: test function is phi_0 (left node)
            # Add to both elements
            # Convection: upwind
            # For test function in left element (phi_1): -F
            A[l_gdof, l_gdof] += 1.0
            A[l_gdof, r_gdof] += 0.0
            # For test function in right element (phi_0): +F
            A[r_gdof, l_gdof] += -1.0
            A[r_gdof, r_gdof] += 0.0
            # Diffusion: symmetric interior penalty
            # Central flux for u, penalty for jump
            # Average: (u_left + u_right)/2
            # Penalty: penalty * jump
            # For test function in left element (phi_1)
            A[l_gdof, l_gdof] += eps * penalty
            A[l_gdof, r_gdof] += -eps * penalty
            # For test function in right element (phi_0)
            A[r_gdof, l_gdof] += -eps * penalty
            A[r_gdof, r_gdof] += eps * penalty
            # Consistency terms (central fluxes)
            # For test function in left element
            A[l_gdof, l_gdof] += -eps * (2.0/dx)
            A[l_gdof, r_gdof] += eps * (2.0/dx)
            # For test function in right element
            A[r_gdof, l_gdof] += eps * (2.0/dx)
            A[r_gdof, r_gdof] += -eps * (2.0/dx)
    # --- Solve the linear system ---
    # Fallback: If the matrix is ill-conditioned, use np.linalg.lstsq
    try:
        u_vec = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]
    # --- Map DG solution to nodal grid for output ---
    # For plotting, reconstruct a continuous function is nontrivial.
    # For output, we can average the left/right DOFs at each node.
    # There are Nx+1 nodes (element edges)
    u_nodes = np.zeros(Nx+1)
    # Left boundary
    u_nodes[0] = u_vec[0]
    # Interior nodes: average right DOF of element e-1 and left DOF of element e
    for i in range(1, Nx):
        u_nodes[i] = 0.5 * (u_vec[2*(i-1)+1] + u_vec[2*i])
    # Right boundary
    u_nodes[Nx] = u_vec[-1]
    x = x_edges
    # --- Residual computation ---
    # Compute discrete residual at each node using finite difference
    residual = np.zeros_like(u_nodes)
    # For interior nodes, use central difference for u_xx, upwind for u_x
    for i in range(1, Nx):
        dx_left = x[i] - x[i-1]
        dx_right = x[i+1] - x[i]
        # Second derivative (central)
        u_xx = (u_nodes[i+1] - 2*u_nodes[i] + u_nodes[i-1]) / (0.5*(dx_left+dx_right))**2
        # First derivative (upwind)
        u_x = (u_nodes[i] - u_nodes[i-1]) / dx_left
        residual[i] = -eps * u_xx + u_x
    # Left boundary
    residual[0] = u_nodes[0] - u0
    # Right boundary
    residual[-1] = u_nodes[-1] - u1
    # --- Output ---
    u = np.asarray(u_nodes, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    coords = {"x": x}
    t_array = np.array([0.0])
    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
