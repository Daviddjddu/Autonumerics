import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Extract parameters ---
    # Domain
    x_bounds = None
    if "domain" in pde_spec and "bounds" in pde_spec["domain"] and "x" in pde_spec["domain"]["bounds"]:
        x_bounds = pde_spec["domain"]["bounds"]["x"]
    elif "domain" in pde_spec and "x_min" in pde_spec["domain"] and "x_max" in pde_spec["domain"]:
        x_bounds = [pde_spec["domain"]["x_min"], pde_spec["domain"]["x_max"]]
    else:
        x_bounds = [0.0, 1.0]
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])

    # Parameters
    eps = 1e-3
    if "parameters" in pde_spec and "eps" in pde_spec["parameters"]:
        eps = float(pde_spec["parameters"]["eps"])

    # Grid size
    Nx = 40
    if "spatial_discretization" in plan and "Nx" in plan["spatial_discretization"]:
        if plan["spatial_discretization"]["Nx"] is not None:
            Nx = int(plan["spatial_discretization"]["Nx"])
    if Nx < 3:
        Nx = 3  # minimum for Chebyshev collocation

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
            if "u(0)" in vals:
                bc_left = float(vals["u(0)"])
            if "u(1)" in vals:
                bc_right = float(vals["u(1)"])

    # --- Chebyshev collocation points and differentiation matrices ---
    def chebyshev_points_and_D(N, a, b):
        # Chebyshev-Gauss-Lobatto points on [-1,1]
        k = np.arange(N)
        x_cheb = np.cos(np.pi * k / (N - 1))
        # Map to [a, b]
        x_phys = 0.5 * (b - a) * (x_cheb + 1) + a

        # Chebyshev differentiation matrix (Trefethen 2000, p.54)
        c = np.ones(N)
        c[0] = 2
        c[-1] = 2
        c = c * ((-1) ** k)
        X = np.tile(x_cheb, (N, 1))
        dX = X - X.T + np.eye(N)
        D = np.outer(c, 1 / c) / (dX)
        D = D - np.diag(np.sum(D, axis=1))
        # Rescale for [a, b]
        D = 2.0 / (b - a) * D
        return x_phys, D

    x, D = chebyshev_points_and_D(Nx, x0, x1)
    D2 = np.dot(D, D)

    # --- Assemble system matrix for steady -eps*u_xx + u_x = 0 ---
    # The unknowns are u[0],...,u[Nx-1] at Chebyshev points x[0],...,x[Nx-1]
    # Apply Dirichlet BCs at x[0] and x[-1]
    A = -eps * D2 + D
    b = np.zeros(Nx)

    # Dirichlet BCs: enforce u[0]=bc_left, u[-1]=bc_right
    # Replace first and last rows of A, and set b accordingly
    A[0, :] = 0.0
    A[0, 0] = 1.0
    b[0] = bc_left
    A[-1, :] = 0.0
    A[-1, -1] = 1.0
    b[-1] = bc_right

    # --- Solve the linear system ---
    try:
        u = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # Fallback: use least squares if singular
        u = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- Residual computation ---
    # Compute residual at all points: r = -eps*u_xx + u_x
    u_x = D @ u
    u_xx = D2 @ u
    residual = -eps * u_xx + u_x
    # For Dirichlet BCs, residual at boundaries is difference from BC value
    residual[0] = u[0] - bc_left
    residual[-1] = u[-1] - bc_right

    # --- Output formatting ---
    coords = {"x": x}
    t_array = np.array([0.0])  # steady problem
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
