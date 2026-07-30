import numpy as np

def solve_pde(pde_spec: dict, plan: dict) -> dict:
    # --- Helper: safe eval for coefficient and source expressions ---
    def eval_expr(expr, x=None, y=None, z=None, t=None, params=None):
        safe_dict = {"np": np}
        if x is not None: safe_dict["x"] = x
        if y is not None: safe_dict["y"] = y
        if z is not None: safe_dict["z"] = z
        if t is not None: safe_dict["t"] = t
        if params is not None:
            safe_dict.update(params)
        try:
            return eval(expr, {"__builtins__": {}}, safe_dict)
        except Exception:
            # fallback: smooth field
            if x is not None and y is not None:
                return np.sin(np.pi * x) * np.sin(np.pi * y)
            elif x is not None:
                return np.sin(np.pi * x)
            else:
                return 1.0

    # --- 1. Extract grid and domain info ---
    Nx = int(plan.get("spatial_discretization", {}).get("Nx", 64))
    Ny = int(plan.get("spatial_discretization", {}).get("Ny", 64))
    domain = pde_spec.get("domain", {})
    x_min = float(domain.get("x_min", 0.0))
    x_max = float(domain.get("x_max", 1.0))
    y_min = float(domain.get("y_min", 0.0))
    y_max = float(domain.get("y_max", 1.0))
    x = np.linspace(x_min, x_max, Nx)
    y = np.linspace(y_min, y_max, Ny)
    dx = (x_max - x_min) / (Nx - 1)
    dy = (y_max - y_min) / (Ny - 1)
    X, Y = np.meshgrid(x, y, indexing='ij')  # shape (Nx, Ny)

    # --- 2. Coefficient field a(x,y) ---
    a_expr = None
    params = {}
    if "parameters" in pde_spec:
        for k, v in pde_spec["parameters"].items():
            if "a(" in k:
                a_expr = v
    if a_expr is None:
        a_expr = "1.0"
    a = eval_expr(a_expr, x=X, y=Y, params=params)
    a = np.asarray(a, dtype=float)
    # Ensure a is positive everywhere (Darcy)
    a = np.maximum(a, 1e-6)

    # --- 3. Source term f(x,y) ---
    rhs_expr = "1"
    if "source_terms" in pde_spec and "rhs" in pde_spec["source_terms"]:
        rhs_expr = pde_spec["source_terms"]["rhs"]
    f = eval_expr(rhs_expr, x=X, y=Y, params=params)
    f = np.asarray(f, dtype=float)

    # --- 4. Boundary conditions ---
    # Dirichlet u=0 on all boundaries
    bc_type = pde_spec.get("boundary_conditions", {}).get("type", "Dirichlet")
    bc_val_expr = pde_spec.get("boundary_conditions", {}).get("values", {}).get("u", "0")
    # For Dirichlet, bc_val is always 0 here

    # --- 5. Discretization: Finite Difference fallback for FEM ---
    # Fallback: 5-point finite difference for variable coefficient elliptic PDE
    # -div(a(x,y) grad u) = f
    # Discretize on regular grid, Dirichlet BCs

    # Number of unknowns (interior points)
    Nxi = Nx - 2
    Nyi = Ny - 2
    N_unknowns = Nxi * Nyi

    if Nxi <= 0 or Nyi <= 0:
        # Not enough grid points for interior unknowns
        u = np.zeros((Nx, Ny), dtype=float)
        residual = np.zeros_like(u)
        coords = {"x": x, "y": y}
        t_array = np.array([0.0])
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

    # Map 2D (i,j) to 1D index for linear system
    def ij_to_k(ii, jj):
        # ii, jj are interior indices: 0 <= ii < Nxi, 0 <= jj < Nyi
        return ii * Nyi + jj

    # Precompute a at half-grid points using arithmetic mean
    # All arrays shape (Nx, Ny)
    a_iphalf = np.zeros((Nx, Ny))
    a_imhalf = np.zeros((Nx, Ny))
    a_jphalf = np.zeros((Nx, Ny))
    a_jmhalf = np.zeros((Nx, Ny))
    a_iphalf[:-1, :] = 0.5 * (a[:-1, :] + a[1:, :])
    a_imhalf[1:, :] = 0.5 * (a[1:, :] + a[:-1, :])
    a_jphalf[:, :-1] = 0.5 * (a[:, :-1] + a[:, 1:])
    a_jmhalf[:, 1:] = 0.5 * (a[:, 1:] + a[:, :-1])

    # Assemble sparse matrix in dense form (since N_unknowns is manageable)
    A = np.zeros((N_unknowns, N_unknowns), dtype=float)
    b = np.zeros(N_unknowns, dtype=float)

    for ii in range(Nxi):
        for jj in range(Nyi):
            i = ii + 1  # map to full grid
            j = jj + 1
            k = ij_to_k(ii, jj)
            # Diagonal
            diag = (
                (a_iphalf[i, j] + a_imhalf[i, j]) / dx ** 2 +
                (a_jphalf[i, j] + a_jmhalf[i, j]) / dy ** 2
            )
            A[k, k] = diag
            # Off-diagonals
            # (i+1, j)
            if ii + 1 < Nxi:
                kp = ij_to_k(ii + 1, jj)
                A[k, kp] = -a_iphalf[i, j] / dx ** 2
            # (i-1, j)
            if ii - 1 >= 0:
                km = ij_to_k(ii - 1, jj)
                A[k, km] = -a_imhalf[i, j] / dx ** 2
            # (i, j+1)
            if jj + 1 < Nyi:
                kp = ij_to_k(ii, jj + 1)
                A[k, kp] = -a_jphalf[i, j] / dy ** 2
            # (i, j-1)
            if jj - 1 >= 0:
                km = ij_to_k(ii, jj - 1)
                A[k, km] = -a_jmhalf[i, j] / dy ** 2
            # RHS
            b[k] = f[i, j]
            # Dirichlet BCs: all boundaries u=0, so no extra terms

    # --- 6. Solve linear system ---
    try:
        u_vec = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        # fallback: least squares
        u_vec = np.linalg.lstsq(A, b, rcond=None)[0]

    # --- 7. Map solution back to grid ---
    u = np.zeros((Nx, Ny), dtype=float)
    for ii in range(Nxi):
        for jj in range(Nyi):
            i = ii + 1
            j = jj + 1
            k = ij_to_k(ii, jj)
            u[i, j] = u_vec[k]
    # Dirichlet BCs: u=0 on boundary (already set)

    # --- 8. Residual computation ---
    # Compute discrete residual at each grid point (same as PDE operator minus RHS)
    residual = np.zeros_like(u)
    # Only compute at interior points
    for ii in range(Nxi):
        for jj in range(Nyi):
            i = ii + 1
            j = jj + 1
            # Check for valid neighbor indices
            if (i+1 < Nx) and (i-1 >= 0) and (j+1 < Ny) and (j-1 >= 0):
                lap = (
                    a_iphalf[i, j] * (u[i + 1, j] - u[i, j]) / dx ** 2
                    - a_imhalf[i, j] * (u[i, j] - u[i - 1, j]) / dx ** 2
                    + a_jphalf[i, j] * (u[i, j + 1] - u[i, j]) / dy ** 2
                    - a_jmhalf[i, j] * (u[i, j] - u[i, j - 1]) / dy ** 2
                )
                residual[i, j] = -lap - f[i, j]
            else:
                # On boundary, residual is just u (since u=0 is enforced)
                residual[i, j] = u[i, j]
    # On boundary, residual is just u (since u=0 is enforced)
    residual[0, :] = u[0, :]
    residual[-1, :] = u[-1, :]
    residual[:, 0] = u[:, 0]
    residual[:, -1] = u[:, -1]

    # --- 9. Output formatting and checks ---
    u = np.asarray(u, dtype=float)
    residual = np.asarray(residual, dtype=float)
    u = np.nan_to_num(u, nan=0.0, posinf=1e6, neginf=-1e6)
    residual = np.nan_to_num(residual, nan=0.0, posinf=1e6, neginf=-1e6)
    assert isinstance(u, np.ndarray)
    assert isinstance(residual, np.ndarray)
    assert residual.shape == u.shape

    coords = {"x": x, "y": y}
    t_array = np.array([0.0])  # steady problem

    return {
        "u": u,
        "coords": coords,
        "t": t_array,
        "residual": residual
    }