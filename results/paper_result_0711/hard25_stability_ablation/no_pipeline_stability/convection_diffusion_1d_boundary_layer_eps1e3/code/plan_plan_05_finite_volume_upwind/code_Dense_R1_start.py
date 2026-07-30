import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = pde_spec.get("domain", {}).get("bounds", {}).get("x", [0.0, 1.0])
    x_min, x_max = x_bounds[0], x_bounds[1]
    # Grid size
    Nx = plan.get("spatial_discretization", {}).get("Nx", 101)
    if Nx is None:
        Nx = 101
    # PDE parameters
    eps = pde_spec.get("parameters", {}).get("eps", 1e-3)
    # Boundary conditions
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})
    u0 = bc_vals.get("u(0)", 0.0)
    u1 = bc_vals.get("u(1)", 1.0)
    # Coordinates
    x = np.linspace(x_min, x_max, Nx)
    dx = (x_max - x_min) / (Nx - 1)
    coords = {"x": x}
    # No time dependence
    t = np.array([0.0])
    # --- Build finite volume system ---
    # Cell centers and faces
    xc = x.copy()  # cell centers
    xf = np.linspace(x_min, x_max, Nx+1)  # cell faces
    # For upwind: convection to the right (positive), so upwind is left cell
    # System: A u = b
    A = np.zeros((Nx, Nx))
    b = np.zeros(Nx)
    # Loop over cells
    for i in range(Nx):
        # Left and right faces
        if i == 0:
            # Left boundary cell
            # Dirichlet at left: u[0] = u0
            A[i, i] = 1.0
            b[i] = u0
        elif i == Nx-1:
            # Right boundary cell
            # Dirichlet at right: u[-1] = u1
            A[i, i] = 1.0
            b[i] = u1
        else:
            # Interior cell
            # Diffusion fluxes (central difference)
            D = eps
            # Left face (i-1/2)
            diff_left = D / dx * (1.0)
            # Right face (i+1/2)
            diff_right = D / dx * (1.0)
            # Convection fluxes (upwind, positive velocity to right)
            v = 1.0  # coefficient of u_x
            # Upwind: flux at left face uses u[i-1], at right face uses u[i]
            conv_left = v * 1.0
            conv_right = v * 1.0
            # Discretize steady FV:
            # -eps*(u[i]-u[i-1])/dx + eps*(u[i+1]-u[i])/dx + (u[i]-u[i-1])/dx = 0
            # But with FV, convection is upwinded:
            # Flux at left face: F_{i-1/2} = v*u[i-1]
            # Flux at right face: F_{i+1/2} = v*u[i]
            # So, for cell i:
            # -eps*(u[i]-u[i-1])/dx + eps*(u[i+1]-u[i])/dx + v*(u[i]-u[i-1]) = 0
            # Rearranged:
            # [-(eps/dx) - v] * u[i-1] + [2*eps/dx + v] * u[i] + [-(eps/dx)] * u[i+1] = 0
            # But for FV, the convection term is (F_{i+1/2} - F_{i-1/2})/dx
            # F_{i-1/2} = v * u[i-1] (since v>0)
            # F_{i+1/2} = v * u[i]
            # So (v*u[i] - v*u[i-1])/dx = v*(u[i] - u[i-1])/dx
            # The diffusion term is (D*(u[i+1]-u[i])/dx - D*(u[i]-u[i-1])/dx)/dx = D*(u[i+1] - 2u[i] + u[i-1])/dx^2
            # So the full FV equation:
            # D*(u[i+1] - 2u[i] + u[i-1])/dx^2 + v*(u[i] - u[i-1])/dx = 0
            # Coefficients:
            A[i, i-1] = D/dx**2 - v/dx
            A[i, i]   = -2*D/dx**2 + v/dx
            A[i, i+1] = D/dx**2
            b[i] = 0.0
    # --- Solve the linear system ---
    try:
        u = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: use np.linalg.lstsq
        u = np.linalg.lstsq(A, b, rcond=None)[0]
    # --- Compute residual ---
    # Residual: discrete PDE at each point (including boundaries)
    residual = np.zeros_like(u)
    for i in range(Nx):
        if i == 0:
            # Dirichlet BC
            residual[i] = u[i] - u0
        elif i == Nx-1:
            residual[i] = u[i] - u1
        else:
            # Discrete operator at cell i
            # D*(u[i+1] - 2u[i] + u[i-1])/dx^2 + v*(u[i] - u[i-1])/dx
            res = eps*(u[i+1] - 2*u[i] + u[i-1])/dx**2 + 1.0*(u[i] - u[i-1])/dx
            residual[i] = res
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
        "t": t,
        "residual": residual
    }
