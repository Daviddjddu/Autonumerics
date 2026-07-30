import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: Evaluate boundary condition expressions safely ---
    def eval_expr(expr, x=None, y=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None:
            safe_dict["x"] = x
        if y is not None:
            safe_dict["y"] = y
        if t is not None:
            safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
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

    # --- Extract domain and grid info ---
    bounds = pde_spec.get("domain", {}).get("bounds", {})
    x_min, x_max = bounds.get("x", [0.0, 1.0])
    y_min, y_max = bounds.get("y", [0.0, 1.0])
    Nx = plan.get("spatial_discretization", {}).get("Nx", 50)
    Ny = plan.get("spatial_discretization", {}).get("Ny", None)
    if Ny is None:
        Ny = Nx

    # --- Build grid ---
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1) if Nx > 1 else 1.0
    dy = (y_max - y_min) / (Ny - 1) if Ny > 1 else 1.0
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # --- Boundary conditions ---
    bc = pde_spec.get("boundary_conditions", {})
    bc_type = bc.get("type", "Dirichlet")
    bc_vals = bc.get("values", {})

    # Prepare boundary value arrays
    # Bottom: y=0
    u_bottom = eval_expr(bc_vals.get("u(x,0)", "0"), x=x, y=y_min)
    # Top: y=1
    u_top = eval_expr(bc_vals.get("u(x,1)", "0"), x=x, y=y_max)
    # Left: x=0
    u_left = eval_expr(bc_vals.get("u(0,y)", "0"), y=y, x=x_min)
    # Right: x=1
    u_right = eval_expr(bc_vals.get("u(1,y)", "0"), y=y, x=x_max)

    # Make sure boundary arrays are 1D and of correct length
    u_bottom = np.asarray(u_bottom).reshape(-1)
    u_top = np.asarray(u_top).reshape(-1)
    u_left = np.asarray(u_left).reshape(-1)
    u_right = np.asarray(u_right).reshape(-1)

    # --- Setup linear system for interior points ---
    # Unknowns: u[i,j] for 1 <= i <= Nx-2, 1 <= j <= Ny-2
    Nix = Nx - 2
    Niy = Ny - 2
    N_unknowns = Nix * Niy

    A = np.zeros((N_unknowns, N_unknowns))
    b = np.zeros(N_unknowns)

    # The boundary arrays are indexed by x for u_bottom/u_top and by y for u_left/u_right
    # So, for a given (i,j), x index is i, y index is j

    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            k = (i-1)*Niy + (j-1)
            # Laplace: (u[i+1,j] - 2u[i,j] + u[i-1,j])/dx^2 + (u[i,j+1] - 2u[i,j] + u[i,j-1])/dy^2 = 0
            A[k, k] = -2.0/dx**2 -2.0/dy**2
            # Neighbor in x+
            if i+1 == Nx-1:
                # right boundary at x = x_max, so use u_right[j]
                b[k] -= u_right[j]
            else:
                kp = (i)*(Niy) + (j-1)
                A[k, kp] = 1.0/dx**2
            # Neighbor in x-
            if i-1 == 0:
                # left boundary at x = x_min, so use u_left[j]
                b[k] -= u_left[j]
            else:
                km = (i-2)*(Niy) + (j-1)
                A[k, km] = 1.0/dx**2
            # Neighbor in y+
            if j+1 == Ny-1:
                # top boundary at y = y_max, so use u_top[i]
                b[k] -= u_top[i]
            else:
                kp = (i-1)*(Niy) + (j)
                A[k, kp] = 1.0/dy**2
            # Neighbor in y-
            if j-1 == 0:
                # bottom boundary at y = y_min, so use u_bottom[i]
                b[k] -= u_bottom[i]
            else:
                km = (i-1)*(Niy) + (j-2)
                A[k, km] = 1.0/dy**2

    # --- Solve the linear system ---
    try:
        u_interior = np.linalg.solve(A, b)
    except Exception:
        u_interior = np.zeros(N_unknowns)

    # --- Build full solution grid ---
    u = np.zeros((Nx, Ny))
    # Set Dirichlet boundaries
    u[0, :] = u_left
    u[-1, :] = u_right
    u[:, 0] = u_bottom
    u[:, -1] = u_top
    # Set interior
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            k = (i-1)*Niy + (j-1)
            u[i, j] = u_interior[k]

    # --- Residual computation ---
    residual = np.zeros_like(u)
    for i in range(1, Nx-1):
        for j in range(1, Ny-1):
            lap = (
                (u[i+1, j] - 2*u[i, j] + u[i-1, j]) / dx**2 +
                (u[i, j+1] - 2*u[i, j] + u[i, j-1]) / dy**2
            )
            residual[i, j] = lap

    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = None  # steady problem

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }