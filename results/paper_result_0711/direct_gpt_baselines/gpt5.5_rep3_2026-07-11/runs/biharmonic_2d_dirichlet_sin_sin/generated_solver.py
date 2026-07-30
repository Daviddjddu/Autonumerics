import numpy as np

def solve_pde(pde_spec, plan):
    """
    NumPy-only solver for the steady 2D biharmonic/Navier problem

        Δ² u = g(x,y)  on [x0,x1] x [y0,y1]
        u = 0, Δu = 0 on the boundary.

    The Navier biharmonic problem is solved as two Dirichlet Poisson problems:

        Δw = g,  w = 0 on boundary
        Δu = w,  u = 0 on boundary

    using a sine-eigenvector diagonalization of the standard second-order
    finite-difference Laplacian.
    """

    domain = pde_spec.get("domain", {})
    bounds = domain.get("bounds", {})

    x0, x1 = bounds.get("x", [domain.get("x_min", 0.0), domain.get("x_max", 1.0)])
    y0, y1 = bounds.get("y", [domain.get("y_min", 0.0), domain.get("y_max", 1.0)])

    # Grid choice. Allow optional override from plan, otherwise use a moderate
    # direct spectral-FD grid.
    nx = int(plan.get("nx", plan.get("num_x", plan.get("N", 65)))) if isinstance(plan, dict) else 65
    ny = int(plan.get("ny", plan.get("num_y", plan.get("N", 65)))) if isinstance(plan, dict) else 65

    nx = max(nx, 5)
    ny = max(ny, 5)

    x = np.linspace(float(x0), float(x1), nx)
    y = np.linspace(float(y0), float(y1), ny)
    hx = (float(x1) - float(x0)) / (nx - 1)
    hy = (float(y1) - float(y0)) / (ny - 1)

    X, Y = np.meshgrid(x, y, indexing="ij")

    # Evaluate forcing g.
    source_terms = pde_spec.get("source_terms", {}) or {}
    forcing = pde_spec.get("forcing", {}) or {}

    g_expr = (
        source_terms.get("g")
        or source_terms.get("g_expression")
        or forcing.get("g")
        or forcing.get("g_expression")
    )

    if g_expr is None:
        g = np.zeros_like(X)
    elif callable(g_expr):
        g = np.asarray(g_expr(X, Y), dtype=float)
    else:
        namespace = {
            "np": np,
            "x": X,
            "y": Y,
            "X": X,
            "Y": Y,
            "pi": np.pi,
            "sin": np.sin,
            "cos": np.cos,
            "exp": np.exp,
            "sqrt": np.sqrt,
        }
        g = np.asarray(eval(str(g_expr), {"__builtins__": {}}, namespace), dtype=float)
        if g.shape == ():
            g = np.full_like(X, float(g))

    # Interior sizes.
    mx = nx - 2
    my = ny - 2

    def sine_basis(m):
        i = np.arange(1, m + 1, dtype=float)[:, None]
        k = np.arange(1, m + 1, dtype=float)[None, :]
        return np.sqrt(2.0 / (m + 1.0)) * np.sin(np.pi * i * k / (m + 1.0))

    def laplace_eigs(m, h):
        k = np.arange(1, m + 1, dtype=float)
        return -4.0 * np.sin(0.5 * np.pi * k / (m + 1.0)) ** 2 / (h * h)

    Sx = sine_basis(mx)
    Sy = sine_basis(my)
    lamx = laplace_eigs(mx, hx)
    lamy = laplace_eigs(my, hy)
    denom = lamx[:, None] + lamy[None, :]

    def solve_dirichlet_poisson(rhs_full):
        rhs = rhs_full[1:-1, 1:-1]
        rhs_hat = Sx.T @ rhs @ Sy
        sol_hat = rhs_hat / denom
        sol_inner = Sx @ sol_hat @ Sy.T

        sol = np.zeros((nx, ny), dtype=float)
        sol[1:-1, 1:-1] = sol_inner
        return sol

    # First solve Δw = g with w = 0.
    w = solve_dirichlet_poisson(g)

    # Then solve Δu = w with u = 0.
    u = solve_dirichlet_poisson(w)

    def discrete_laplacian_zero_dirichlet(a):
        out = np.zeros_like(a, dtype=float)
        out[1:-1, 1:-1] = (
            (a[2:, 1:-1] - 2.0 * a[1:-1, 1:-1] + a[:-2, 1:-1]) / (hx * hx)
            + (a[1:-1, 2:] - 2.0 * a[1:-1, 1:-1] + a[1:-1, :-2]) / (hy * hy)
        )
        return out

    lap_u = discrete_laplian_u = discrete_laplacian_zero_dirichlet(u)

    # Enforce Navier boundary value Δu = 0 in the auxiliary field before applying
    # the second Laplacian.
    lap_u_for_biharmonic = lap_u.copy()
    lap_u_for_biharmonic[0, :] = 0.0
    lap_u_for_biharmonic[-1, :] = 0.0
    lap_u_for_biharmonic[:, 0] = 0.0
    lap_u_for_biharmonic[:, -1] = 0.0

    bih_u = discrete_laplacian_zero_dirichlet(lap_u_for_biharmonic)

    residual = np.zeros_like(u, dtype=float)
    residual[1:-1, 1:-1] = bih_u[1:-1, 1:-1] - g[1:-1, 1:-1]

    # Boundary residual reflects the essential condition u=0.  It is exactly zero
    # for this construction, up to floating-point representation.
    residual[0, :] = u[0, :]
    residual[-1, :] = u[-1, :]
    residual[:, 0] = u[:, 0]
    residual[:, -1] = u[:, -1]

    return {
        "u": u,
        "coords": {
            "x": x,
            "y": y,
            "X": X,
            "Y": Y,
        },
        "residual": residual,
    }
