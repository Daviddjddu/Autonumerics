import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract domain and discretization ---
    # Domain bounds
    x_bounds = None
    if "domain" in pde_spec:
        if "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
            x_bounds = pde_spec["domain"]["bounds"]["x"]
        elif "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
            x_bounds = [pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]]
    if x_bounds is None:
        x_bounds = [0.0, 1.0]
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])

    # Number of nodes
    Nx = 101  # default
    if "spatial_discretization" in plan and plan["spatial_discretization"] is not None:
        Nx_plan = plan["spatial_discretization"].get("Nx", None)
        if Nx_plan is not None:
            Nx = int(Nx_plan)
    if Nx < 2:
        Nx = 2
    # Uniform grid
    x = np.linspace(x0, x1, Nx)
    dx = (x1 - x0) / (Nx - 1)

    # PDE parameters
    eps = 1e-3
    if "parameters" in pde_spec and "eps" in pde_spec["parameters"]:
        eps = float(pde_spec["parameters"]["eps"])

    # Boundary conditions
    bc_type = "Dirichlet"
    bc_left = 0.0
    bc_right = 1.0
    if "boundary_conditions" in pde_spec:
        bc = pde_spec["boundary_conditions"]
        if "type" in bc:
            bc_type = bc["type"]
        if "values" in bc:
            vals = bc["values"]
            # Try to extract left and right Dirichlet values
            if "u(0)" in vals:
                bc_left = float(vals["u(0)"])
            elif "left" in vals:
                bc_left = float(vals["left"])
            if "u(1)" in vals:
                bc_right = float(vals["u(1)"])
            elif "right" in vals:
                bc_right = float(vals["right"])

    # --- Assemble FEM system ---
    # Linear Lagrange elements, uniform mesh
    # u(x) = sum_j U_j * phi_j(x)
    # -eps u_xx + u_x = 0
    # Weak form: Find u in V s.t.
    #   ∫ [eps u_x v_x + u_x v] dx = 0  for all v in V0
    # Standard Galerkin, no stabilization

    # Local element matrices (reference element [0,1])
    # For linear elements, phi0(xi) = 1-xi, phi1(xi) = xi, xi in [0,1]
    # dphi0/dxi = -1, dphi1/dxi = 1
    # On element [x_i, x_{i+1}], mapping: x = x_i + dx*xi
    # d/dx = d/dxi * dxi/dx = d/dxi * (1/dx)
    # So dphi/dx = dphi/dxi * (1/dx)
    # For each element, assemble local stiffness and convection matrices

    # Precompute local element matrices
    # Stiffness: K_e[i,j] = ∫_0^1 dphi_i/dx * dphi_j/dx * dx = dphi_i/dxi * dphi_j/dxi / dx
    dphi = np.array([-1.0, 1.0])
    Ke = np.outer(dphi, dphi) / dx  # shape (2,2)
    # Mass: Me[i,j] = ∫_0^1 phi_i * phi_j * dx = dx * ∫_0^1 phi_i(xi) * phi_j(xi) dxi
    # For convection: Ce[i,j] = ∫_0^1 phi_j'(x) * phi_i(x) dx
    # phi_j'(x) = dphi_j/dxi * (1/dx)
    # phi_i(x) = as above
    # ∫_0^1 phi_i(xi) dphi_j/dxi dxi = dphi_j/dxi * ∫_0^1 phi_i(xi) dxi
    # ∫_0^1 phi0(xi) dxi = ∫_0^1 (1-xi) dxi = 1 - 0.5 = 0.5
    # ∫_0^1 phi1(xi) dxi = ∫_0^1 xi dxi = 0.5
    int_phi = np.array([0.5, 0.5])
    Ce = np.zeros((2,2))
    for i in range(2):
        for j in range(2):
            Ce[i,j] = dphi[j] * int_phi[i] / dx

    # Global system size
    N = Nx
    A = np.zeros((N, N))
    b = np.zeros(N)

    # Assemble global matrix
    for elem in range(N-1):
        nodes = [elem, elem+1]
        # Local matrix: eps*Ke + Ce
        local_A = eps * Ke + Ce
        for i_local, i_global in enumerate(nodes):
            for j_local, j_global in enumerate(nodes):
                A[i_global, j_global] += local_A[i_local, j_local]
            # No source term, so b=0

    # Apply Dirichlet BCs
    # u[0] = bc_left, u[-1] = bc_right
    # Modify A and b accordingly
    # Left BC
    A[0,:] = 0.0
    A[0,0] = 1.0
    b[0] = bc_left
    # Right BC
    A[-1,:] = 0.0
    A[-1,-1] = 1.0
    b[-1] = bc_right

    # --- Solve the linear system ---
    try:
        u = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: use least squares
        u = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- Residual computation ---
    # Compute residual at nodes: r = -eps*u_xx + u_x
    # Use central differences for interior, one-sided for boundaries
    residual = np.zeros_like(u)
    # For interior nodes
    for i in range(1, N-1):
        u_xx = (u[i-1] - 2*u[i] + u[i+1]) / dx**2
        u_x = (u[i+1] - u[i-1]) / (2*dx)
        residual[i] = -eps * u_xx + u_x
    # Left boundary (one-sided)
    u_xx = (2*u[0] - 5*u[1] + 4*u[2] - u[3]) / dx**2  # 2nd order one-sided
    u_x = (-3*u[0] + 4*u[1] - u[2]) / (2*dx)
    residual[0] = -eps * u_xx + u_x
    # Right boundary (one-sided)
    u_xx = (2*u[-1] - 5*u[-2] + 4*u[-3] - u[-4]) / dx**2
    u_x = (3*u[-1] - 4*u[-2] + u[-3]) / (2*dx)
    residual[-1] = -eps * u_xx + u_x

    # --- Output formatting ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x}
    t_array = np.array([0.0])  # steady problem

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }
