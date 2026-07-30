import numpy as np

def solve_pde(pde_spec, plan):
    def _get_bounds(spec):
        domain = spec.get("domain", {})
        bounds = domain.get("bounds", {})
        if "x" in bounds:
            x_min, x_max = float(bounds["x"][0]), float(bounds["x"][1])
        else:
            x_min = float(domain.get("x_min", 0.0))
            x_max = float(domain.get("x_max", 1.0))
        if "y" in bounds:
            y_min, y_max = float(bounds["y"][0]), float(bounds["y"][1])
        else:
            y_min = float(domain.get("y_min", 0.0))
            y_max = float(domain.get("y_max", 1.0))
        return x_min, x_max, y_min, y_max

    def _safe_eval(expr, x_val, y_val):
        env = {
            "np": np,
            "x": x_val,
            "y": y_val,
            "pi": np.pi,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "sinh": np.sinh,
            "cosh": np.cosh,
            "tanh": np.tanh,
            "exp": np.exp,
            "sqrt": np.sqrt,
            "log": np.log,
            "abs": np.abs,
            "minimum": np.minimum,
            "maximum": np.maximum,
        }
        return eval(str(expr), {"__builtins__": {}}, env)

    def _const_eval(s):
        return float(_safe_eval(s, 0.0, 0.0))

    def _parse_bc_key(key, x_min, x_max, y_min, y_max):
        s = str(key).replace(" ", "")
        if not (s.startswith("u(") and s.endswith(")")):
            return None
        inner = s[2:-1]
        parts = inner.split(",")
        if len(parts) != 2:
            return None
        a, b = parts[0], parts[1]
        tol = 1e-10 * max(1.0, abs(x_min), abs(x_max), abs(y_min), abs(y_max))

        if a == "x" and b != "y":
            try:
                y_c = _const_eval(b)
            except Exception:
                return None
            if abs(y_c - y_min) <= tol:
                return "bottom"
            if abs(y_c - y_max) <= tol:
                return "top"

        if b == "y" and a != "x":
            try:
                x_c = _const_eval(a)
            except Exception:
                return None
            if abs(x_c - x_min) <= tol:
                return "left"
            if abs(x_c - x_max) <= tol:
                return "right"

        return None

    def _edge_value(expr, x_edge, y_edge):
        val = _safe_eval(expr, x_edge, y_edge)
        arr = np.asarray(val, dtype=float)
        target_shape = np.broadcast(x_edge, y_edge).shape
        if arr.shape == ():
            arr = np.full(target_shape, float(arr), dtype=float)
        else:
            arr = np.broadcast_to(arr, target_shape).astype(float).copy()
        return arr

    x_min, x_max, y_min, y_max = _get_bounds(pde_spec)

    grid_plan = {}
    if isinstance(plan, dict):
        grid_plan = plan.get("grid", {}) or {}
    nx = int(grid_plan.get("nx", plan.get("nx", 129) if isinstance(plan, dict) else 129))
    ny = int(grid_plan.get("ny", plan.get("ny", 129) if isinstance(plan, dict) else 129))
    nx = max(nx, 3)
    ny = max(ny, 3)

    x = np.linspace(x_min, x_max, nx)
    y = np.linspace(y_min, y_max, ny)
    hx = (x_max - x_min) / (nx - 1)
    hy = (y_max - y_min) / (ny - 1)

    if hx <= 0 or hy <= 0:
        raise ValueError("Invalid spatial domain bounds.")

    u = np.zeros((nx, ny), dtype=float)

    bc_values = (
        pde_spec.get("boundary_conditions", {}).get("values", {})
        if isinstance(pde_spec.get("boundary_conditions", {}), dict)
        else {}
    )

    bottom_target = np.zeros(nx, dtype=float)
    top_target = np.zeros(nx, dtype=float)
    left_target = np.zeros(ny, dtype=float)
    right_target = np.zeros(ny, dtype=float)

    specified = {"bottom": False, "top": False, "left": False, "right": False}

    for key, expr in bc_values.items():
        side = _parse_bc_key(key, x_min, x_max, y_min, y_max)
        if side == "bottom":
            bottom_target = _edge_value(expr, x, np.full_like(x, y_min))
            specified["bottom"] = True
        elif side == "top":
            top_target = _edge_value(expr, x, np.full_like(x, y_max))
            specified["top"] = True
        elif side == "left":
            left_target = _edge_value(expr, np.full_like(y, x_min), y)
            specified["left"] = True
        elif side == "right":
            right_target = _edge_value(expr, np.full_like(y, x_max), y)
            specified["right"] = True

    boundary_sum = np.zeros_like(u)
    boundary_count = np.zeros_like(u)

    if specified["bottom"]:
        boundary_sum[:, 0] += bottom_target
        boundary_count[:, 0] += 1.0
    if specified["top"]:
        boundary_sum[:, -1] += top_target
        boundary_count[:, -1] += 1.0
    if specified["left"]:
        boundary_sum[0, :] += left_target
        boundary_count[0, :] += 1.0
    if specified["right"]:
        boundary_sum[-1, :] += right_target
        boundary_count[-1, :] += 1.0

    mask = boundary_count > 0
    u[mask] = boundary_sum[mask] / boundary_count[mask]

    mx = nx - 2
    my = ny - 2
    hx2 = hx * hx
    hy2 = hy * hy

    tx = np.zeros((mx, mx), dtype=float)
    ty = np.zeros((my, my), dtype=float)

    if mx > 0:
        idx = np.arange(mx)
        tx[idx, idx] = -2.0 / hx2
        if mx > 1:
            tx[idx[:-1], idx[1:]] = 1.0 / hx2
            tx[idx[1:], idx[:-1]] = 1.0 / hx2

    if my > 0:
        idx = np.arange(my)
        ty[idx, idx] = -2.0 / hy2
        if my > 1:
            ty[idx[:-1], idx[1:]] = 1.0 / hy2
            ty[idx[1:], idx[:-1]] = 1.0 / hy2

    c = np.zeros((mx, my), dtype=float)
    c[0, :] += u[0, 1:-1] / hx2
    c[-1, :] += u[-1, 1:-1] / hx2
    c[:, 0] += u[1:-1, 0] / hy2
    c[:, -1] += u[1:-1, -1] / hy2

    lx, qx = np.linalg.eigh(tx)
    ly, qy = np.linalg.eigh(ty)

    rhs_hat = qx.T @ (-c) @ qy
    denom = lx[:, None] + ly[None, :]
    interior_hat = rhs_hat / denom
    u[1:-1, 1:-1] = qx @ interior_hat @ qy.T

    residual = np.zeros_like(u)
    residual[1:-1, 1:-1] = (
        (u[:-2, 1:-1] - 2.0 * u[1:-1, 1:-1] + u[2:, 1:-1]) / hx2
        + (u[1:-1, :-2] - 2.0 * u[1:-1, 1:-1] + u[1:-1, 2:]) / hy2
    )

    if specified["bottom"]:
        residual[:, 0] = u[:, 0] - bottom_target
    if specified["top"]:
        residual[:, -1] = u[:, -1] - top_target
    if specified["left"]:
        residual[0, :] = u[0, :] - left_target
    if specified["right"]:
        residual[-1, :] = u[-1, :] - right_target

    return {
        "u": u,
        "coords": {
            "x": x,
            "y": y,
        },
        "residual": residual,
    }
