import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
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
    # 1D grid
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    # Unknown field name
    field_name = "u"
    # --- Assemble FEM system with SUPG stabilization ---
    # For 1D: -eps*u_xx + u_x = 0
    # Linear elements, uniform mesh
    # SUPG stabilization: add tau*(u_x*v_x) to weak form, tau ~ h/(2*|b|), b=1
    # Fallback: implement standard FEM with SUPG stabilization for 1D
    # Basis: phi_i(x), linear hat functions
    # Assemble global stiffness matrix A and RHS b
    A = np.zeros((Nx, Nx))
    rhs = np.zeros(Nx)
    # SUPG stabilization parameter (Brooks & Hughes 1982, for 1D, b=1)
    b_conv = 1.0
    h = dx
    tau = h / (2 * np.abs(b_conv) + 1e-14)
    # Loop over elements
    for elem in range(Nx - 1):
        # Local node indices
        i = elem
        j = elem + 1
        # Local coordinates
        xL = x[i]
        xR = x[j]
        h_e = xR - xL
        # Element mass and stiffness matrices (linear elements)
        # Standard Galerkin
        Ke_diff = (eps / h_e) * np.array([[1, -1], [-1, 1]])
        Ke_conv = (0.5) * np.array([[-1, 1], [-1, 1]])  # int(phi_i' * phi_j) over element
        # SUPG stabilization: tau * (b * phi_j', b * phi_i')
        Ke_SUPG = (b_conv ** 2) * tau / h_e * np.array([[1, -1], [-1, 1]])
        # Total element matrix
        Ke = Ke_diff + Ke_conv + Ke_SUPG
        # Assemble into global matrix
        A[i:i+2, i:i+2] += Ke
        # No source term, so rhs is zero
    # Apply Dirichlet BCs strongly
    # u(0) = u0, u(1) = u1
    # First row
    A[0, :] = 0.0
    A[0, 0] = 1.0
    rhs[0] = u0
    # Last row
    A[-1, :] = 0.0
    A[-1, -1] = 1.0
    rhs[-1] = u1
    # --- Solve the linear system ---
    try:
        u = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        # Fallback: use least squares if singular
        u = np.linalg.lstsq(A, rhs, rcond=None)[0]
    # --- Compute residual at nodes ---
    # Discrete residual: r = -eps*u_xx + u_x
    # Use central differences for interior, one-sided for boundaries
    residual = np.zeros_like(u)
    # Interior nodes
    for i in range(1, Nx-1):
        u_xx = (u[i-1] - 2*u[i] + u[i+1]) / dx**2
        u_x = (u[i+1] - u[i-1]) / (2*dx)
        residual[i] = -eps * u_xx + u_x
    # Boundaries: use one-sided differences
    # Left boundary (i=0)
    u_xx_0 = (2*u[0] - 5*u[1] + 4*u[2] - u[3]) / dx**2  # 2nd order one-sided
    u_x_0 = (-3*u[0] + 4*u[1] - u[2]) / (2*dx)
    residual[0] = -eps * u_xx_0 + u_x_0
    # Right boundary (i=Nx-1)
    u_xx_N = (2*u[-1] - 5*u[-2] + 4*u[-3] - u[-4]) / dx**2
    u_x_N = (3*u[-1] - 4*u[-2] + u[-3]) / (2*dx)
    residual[-1] = -eps * u_xx_N + u_x_N
    # --- Output ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape
    result = {
        "u": u,
        "coords": {"x": x},
        "t": np.array([0.0]),
        "residual": residual
    }
    return result
