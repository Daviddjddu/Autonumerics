import math
import re
import numpy as np
from typing import Dict, Any, Optional, Union, Sequence

try:
    import scipy
    from scipy import special as _scipy_special
except Exception:  # pragma: no cover - SciPy is optional for most benchmarks.
    scipy = None
    _scipy_special = None

AnalyticExpr = Union[str, Sequence[str], Dict[str, str]]
AnalyticSpec = Union[
    str,
    Dict[str, Any],          # wrapper: {"expression": ..., "space_variables": ..., ...}
    Sequence[str],           # list of expressions (multi-field)
    Dict[str, str],          # dict of name -> expression (multi-field)
]

# Regex to safely replace standalone i with 1j (avoid clobbering identifiers like "pi", "sin", "phi", etc.)
_I_TOKEN = re.compile(r"(?<![A-Za-z0-9_])i(?![A-Za-z0-9_])")
_TERNARY_EXPR = re.compile(r"^\s*(.+?)\s+if\s+(.+?)\s+else\s+(.+?)\s*$", re.DOTALL)


def _add_special_function_namespace(ns: Dict[str, Any]) -> None:
    """Expose optional special functions used by analytic reference solutions.

    The evaluator intentionally keeps Python builtins disabled, but analytic
    references should not be limited to a tiny hand-written alias list. Expose
    NumPy through ``np`` and SciPy special functions through module handles,
    then add common aliases for compact textbook formulas.
    """
    ns["math"] = math
    ns["atan2"] = np.arctan2
    ns["arctan2"] = np.arctan2
    ns["asin"] = np.arcsin
    ns["acos"] = np.arccos
    ns["arcsin"] = np.arcsin
    ns["arccos"] = np.arccos
    ns["where"] = np.where
    ns["real"] = np.real
    ns["imag"] = np.imag
    ns["sign"] = np.sign
    ns["floor"] = np.floor
    ns["ceil"] = np.ceil
    ns["heaviside"] = np.heaviside
    if _scipy_special is None:
        return
    ns["scipy"] = scipy
    ns["sp"] = scipy
    ns["special"] = _scipy_special
    ns["scipy_special"] = _scipy_special
    ns["sps"] = _scipy_special
    ns["jv"] = _scipy_special.jv
    ns["besselj"] = _scipy_special.jv
    ns["yv"] = _scipy_special.yv
    ns["iv"] = _scipy_special.iv
    ns["kv"] = _scipy_special.kv
    ns["erf"] = _scipy_special.erf
    ns["erfc"] = _scipy_special.erfc
    ns["gamma"] = _scipy_special.gamma
    ns["gammainc"] = _scipy_special.gammainc
    for order in range(0, 11):
        ns[f"J_{order}"] = lambda z, order=order: _scipy_special.jv(order, z)
        ns[f"J{order}"] = lambda z, order=order: _scipy_special.jv(order, z)

def _preprocess_expr(expr: str) -> str:
    """
    Make common math-style expressions compatible with Python/NumPy:
      - '^' -> '**'
      - standalone 'i' -> '1j' (imag unit)
      - leading "u(...)=..." / "u(...): ..." -> right-hand side only
    """
    expr = expr.strip()
    lhs_match = re.match(r"^\s*[A-Za-z_]\w*\s*\([^)]*\)\s*(?:=|:)\s*(.+)$", expr, flags=re.DOTALL)
    if lhs_match:
        expr = lhs_match.group(1).strip()
    expr = expr.replace("^", "**")
    # NumPy has no sech ufunc; support common specification spelling.
    expr = expr.replace("np.sech(", "sech(")
    ternary_match = _TERNARY_EXPR.match(expr)
    if ternary_match and "np.where" not in expr and "where(" not in expr:
        true_expr, condition_expr, false_expr = (part.strip() for part in ternary_match.groups())
        expr = f"np.where({condition_expr}, {true_expr}, {false_expr})"
    expr = _I_TOKEN.sub("1j", expr)
    return expr

def analytic_solution(
    coords: Dict[str, np.ndarray],
    t_final: Optional[float],
    pde_spec: Dict[str, Any],
    *,
    raise_on_error: bool = False,
    expected_num_fields: Optional[int] = None,
) -> Optional[np.ndarray]:
    """
    PDE-agnostic analytic solution evaluator (multi-D + multi-field).

    Accepts pde_spec["analytic_solution"] in formats (but not limited to):
      A) "np.sin(np.pi*x) * np.exp(-t)"
      B) {"expression": "...", "space_variables": ["x","y"], ...}
      C) {"expression": ["expr0","expr1",...], "stack_axis": 0, ...}
      D) {"expression": {"u":"...", "v":"...", ....}, "field_order":["u","v", ...], "stack_axis":0, ...}
      E) ["expr0","expr1",...]
      F) {"u":"...", "v":"..."}  (preserves dict insertion order unless field_order is supplied)

    Coordinate handling (general):
      - If coords[var] are 1D axes -> builds meshgrid with indexing="ij"
      - If coords[var] are already same-shaped grids -> uses them directly

    Returns:
      scalar field: ndarray of shape (N1, N2, ...)
      multi-field: ndarray stacked along stack_axis, e.g. (n_vars, N1, N2, ...)

    Note: 
      - The exact solution can also be implicit solutions e.g. u(x,t) = x*sin(u).
    """
    anal: AnalyticSpec = pde_spec.get("analytic_solution", None)
    if anal is None:
        return None

    # wrapper defaults
    space_vars = None
    stack_axis = 0
    field_order = None

    # unwrap common wrapper dict
    if isinstance(anal, dict) and ("expression" in anal or "space_variables" in anal or "fields" in anal):
        space_vars = anal.get("space_variables", None)
        stack_axis = anal.get("stack_axis", 0)
        field_order = anal.get("field_order", None)

        expr = anal.get("expression", None)
        if expr is None and "fields" in anal:
            expr = anal["fields"]

        # unwrap nesting patterns sometimes produced by configs
        if isinstance(expr, dict) and "expr" in expr:
            expr = expr["expr"]
        if isinstance(expr, list) and len(expr) == 1:
            expr = expr[0]

        anal = expr


    # infer spatial variables from coords if not provided
    if not space_vars:
        space_vars = [k for k in ("x", "y", "z") if k in coords]

    if not space_vars:
        return None

    if any(v not in coords for v in space_vars):
        requested = set(space_vars)
        if requested.issubset({"r", "theta"}) and {"x", "y"}.issubset(coords):
            space_vars = ["x", "y"]
        elif "r" in requested and {"x", "y"}.issubset(coords):
            space_vars = ["x", "y"]
        elif requested.issubset({"x", "y"}) and {"r", "theta"}.issubset(coords):
            space_vars = ["r", "theta"]
        elif ("x" in requested or "y" in requested) and {"r", "theta"}.issubset(coords):
            space_vars = ["r", "theta"]
        elif raise_on_error:
            missing = [v for v in space_vars if v not in coords]
            raise KeyError(f"analytic_solution space_variables missing from coords: {missing}")
        else:
            return None

    # Pull coordinate arrays
    coord_arrays = [np.asarray(coords[v]) for v in space_vars]

    # Decide whether coords are axes (1D) or already-gridded (same-shape arrays)
    all_1d = all(a.ndim == 1 for a in coord_arrays)
    same_shape = all(a.shape == coord_arrays[0].shape for a in coord_arrays) and coord_arrays[0].ndim >= 1

    if all_1d:
        grids = np.meshgrid(*coord_arrays, indexing="ij")
        grid_shape = grids[0].shape
    elif same_shape:
        # already-gridded coordinates (e.g., X,Y mesh)
        grids = coord_arrays
        grid_shape = grids[0].shape
    else:
        # Mixed / unusual: try meshgrid if they are 1D-like, otherwise give up
        if raise_on_error:
            shapes = {v: np.asarray(coords[v]).shape for v in space_vars}
            raise ValueError(f"Unsupported coord shapes for space_vars={space_vars}: {shapes}")
        return None

    # Safe-ish namespace for eval
    ns: Dict[str, Any] = {"np": np, "__builtins__": {}}

    # Common math functions without "np." prefix (helps user-provided expressions)
    ns.update(
        {
            "exp": np.exp,
            "sin": np.sin,
            "cos": np.cos,
            "tan": np.tan,
            "sinh": np.sinh,
            "cosh": np.cosh,
            "sech": lambda x: 1.0 / np.cosh(x),
            "tanh": np.tanh,
            "sqrt": np.sqrt,
            "log": np.log,
            "abs": np.abs,
            "pi": np.pi,
            "e": np.e,
            "i": 1j,
            "I": 1j,
            "π": np.pi,
            "max": np.maximum,
            "min": np.minimum,
            "lambda": lambda x: x  # dummy lambda function for compatibility
        }
    )
    _add_special_function_namespace(ns)

    # parameters dict (optional, common in benchmark specs)
    params = pde_spec.get("parameters", {}) or {}
    if isinstance(params, dict):
        for k, v in params.items():
            if isinstance(v, (int, float, complex, np.number)):
                ns[k] = v
                
    # numeric coefficients
    coeffs = pde_spec.get("coefficients", {}) or {}
    if isinstance(coeffs, dict):
        for k, v in coeffs.items():
            if isinstance(v, (int, float, complex, np.number)):
                ns[k] = v

    # top-level numeric params
    for k, v in pde_spec.items():
        if isinstance(v, (int, float, complex, np.number)):
            ns[k] = v

    # spatial variables become full grids using the names provided by the spec/coords
    for var, grid in zip(space_vars, grids):
        ns[var] = grid

    # Cartesian aliases for solvers that return polar grids. This lets an
    # evaluator-side exact solution written in x,y be compared against a solver
    # that naturally reports r,theta coordinates.
    if "r" in ns and "theta" in ns and ("x" not in ns or "y" not in ns):
        ns["x"] = ns["r"] * np.cos(ns["theta"])
        ns["y"] = ns["r"] * np.sin(ns["theta"])

    # Common polar aliases for 2D Cartesian grids. This supports exact
    # solutions specified as functions of r and theta, such as L-shaped
    # re-entrant-corner Laplace benchmarks.
    if "x" in ns and "y" in ns:
        polar_origin = None
        if isinstance(pde_spec.get("analytic_solution"), dict):
            polar_origin = pde_spec["analytic_solution"].get("polar_origin")
        if not isinstance(polar_origin, (list, tuple)) or len(polar_origin) != 2:
            polar_origin = (0.0, 0.0)
        x_grid = ns["x"] - float(polar_origin[0])
        y_grid = ns["y"] - float(polar_origin[1])
        ns["r"] = np.sqrt(x_grid * x_grid + y_grid * y_grid)
        theta = np.arctan2(y_grid, x_grid)
        ns["theta"] = np.where(theta < 0.0, theta + 2.0 * np.pi, theta)

    # time
    if t_final is not None:
        ns["t"] = float(t_final)

    if isinstance(pde_spec.get("analytic_solution"), dict):
        aux_defs = (
            pde_spec["analytic_solution"].get("auxiliary_definitions")
            or pde_spec["analytic_solution"].get("auxiliary")
            or {}
        )
        if isinstance(aux_defs, dict):
            for name, aux_expr in aux_defs.items():
                if not isinstance(name, str) or not isinstance(aux_expr, str):
                    continue
                try:
                    ns[name] = eval(_preprocess_expr(aux_expr), ns)
                except Exception as e:
                    if raise_on_error:
                        raise ValueError(
                            f"Could not evaluate analytic auxiliary definition {name}={aux_expr!r}"
                        ) from e
                    return None

    def _eval_one(expr_str: str) -> np.ndarray:
        if not isinstance(expr_str, str):
            raise TypeError(f"Expression must be a string, got {type(expr_str)}")

        expr_str = _preprocess_expr(expr_str)

        out = eval(expr_str, ns)
        if isinstance(out, (list, tuple)):
            components = []
            for component in out:
                array = np.asarray(component)
                if array.shape == ():
                    array = np.full(grid_shape, array, dtype=array.dtype)
                elif array.shape != grid_shape:
                    array = np.broadcast_to(array, grid_shape)
                components.append(array)
            return np.stack(components, axis=0)
        out = np.asarray(out)

        # If expression returned scalar, broadcast to grid shape (preserve dtype, incl. complex)
        if out.shape == ():
            out = np.full(grid_shape, out, dtype=out.dtype)

        # Vector-valued analytic fields (for example Maxwell E or B) carry a
        # leading component axis. Preserve it for later field flattening.
        if out.ndim == len(grid_shape) + 1 and out.shape[1:] == grid_shape:
            return out

        # Ensure broadcast-compatible shape
        if out.shape != grid_shape:
            try:
                out = np.broadcast_to(out, grid_shape)
            except Exception as e:
                raise ValueError(f"Expression produced shape {out.shape}, expected {grid_shape}. Expr={expr_str!r}") from e

        return out

    try:
        # Case 1: single expression -> scalar field
        if isinstance(anal, str):
            return _eval_one(anal)

        # Case 2: list/tuple of expressions -> stack
        if isinstance(anal, (list, tuple)):
            fields = [_eval_one(e) for e in anal]
            return np.stack(fields, axis=stack_axis)

        # Case 3: dict name->expr -> stack, using field_order if provided
        if isinstance(anal, dict):
            if field_order:
                items = [(k, anal[k]) for k in field_order if k in anal]
                missing = [k for k in field_order if k not in anal]
                if missing:
                    raise KeyError(f"analytic_solution missing fields: {missing}")
            else:
                items = list(anal.items())

            # If caller knows numeric channel count, truncate to match
            if expected_num_fields is not None and expected_num_fields > 0:
                items = items[:expected_num_fields]

            fields = []
            for _, expr in items:
                if isinstance(expr, (list, tuple)):
                    fields.extend(_eval_one(component) for component in expr)
                    continue
                value = _eval_one(expr)
                if value.ndim == len(grid_shape) + 1 and value.shape[1:] == grid_shape:
                    fields.extend(value[index] for index in range(value.shape[0]))
                else:
                    fields.append(value)
            if expected_num_fields is not None and expected_num_fields > 0:
                fields = fields[:expected_num_fields]
            return np.stack(fields, axis=stack_axis)


        return None

    except Exception:
        if raise_on_error:
            raise
        return None

def implicit_solution_residual(
    coords: Dict[str, np.ndarray],
    t_final: Optional[float],
    pde_spec: Dict[str, Any],
    u_final: np.ndarray,
    *,
    raise_on_error: bool = False,
) -> Optional[np.ndarray]:
    """
    Evaluate implicit residual r = F(u_final, x, y, z, t, params) on the grid.

    Requires:
      pde_spec["analytic_solution"]["type"] == "implicit"
      pde_spec["analytic_solution"]["equation/expression"] = string for F(...)=0
    """
    anal = pde_spec.get("analytic_solution", None)
    if not isinstance(anal, dict) or anal.get("type", None) != "implicit":
        return None

    eqn = anal.get("equation", None)
    if eqn is None:
        eqn = anal.get("expression", None)
    if not isinstance(eqn, str) or not eqn.strip():
        return None

    # space variables
    space_vars = anal.get("space_variables", None)
    if not space_vars:
        space_vars = [k for k in ("x", "y", "z") if k in coords]
    if not space_vars:
        return None

    # Build grids exactly like analytic_solution()
    coord_arrays = [np.asarray(coords[v]) for v in space_vars]
    all_1d = all(a.ndim == 1 for a in coord_arrays)
    same_shape = all(a.shape == coord_arrays[0].shape for a in coord_arrays) and coord_arrays[0].ndim >= 1

    if all_1d:
        grids = np.meshgrid(*coord_arrays, indexing="ij")
        grid_shape = grids[0].shape
    elif same_shape:
        grids = coord_arrays
        grid_shape = grids[0].shape
    else:
        if raise_on_error:
            shapes = {v: np.asarray(coords[v]).shape for v in space_vars}
            raise ValueError(f"Unsupported coord shapes for space_vars={space_vars}: {shapes}")
        return None

    # Namespace like analytic_solution()
    ns: Dict[str, Any] = {"np": np, "__builtins__": {}}
    ns.update(
        {
            "exp": np.exp, "sin": np.sin, "cos": np.cos, "tan": np.tan,
            "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh,
            "sqrt": np.sqrt, "log": np.log, "abs": np.abs,
            "pi": np.pi, "e": np.e, "i": 1j, "I": 1j, "π": np.pi,
            "max": np.maximum, "min": np.minimum,
        }
    )
    _add_special_function_namespace(ns)

    # parameters
    params = pde_spec.get("parameters", {}) or {}
    if isinstance(params, dict):
        for k, v in params.items():
            if isinstance(v, (int, float, complex, np.number)):
                ns[k] = v

    # coefficients
    coeffs = pde_spec.get("coefficients", {}) or {}
    if isinstance(coeffs, dict):
        for k, v in coeffs.items():
            if isinstance(v, (int, float, complex, np.number)):
                ns[k] = v

    # top-level numeric
    for k, v in pde_spec.items():
        if isinstance(v, (int, float, complex, np.number)):
            ns[k] = v

    # spatial vars (grids)
    for var, grid in zip(space_vars, grids):
        ns[var] = grid

    # time
    if t_final is not None:
        ns["t"] = float(t_final)

    # the unknown itself
    u_arr = np.asarray(u_final)

    # If u_final is multi-field
    # For now: if it has same shape as grid -> scalar u.
    # If it is (C, ...) channels-first, user must write equation using u0,u1,... or provide mapping.
    if u_arr.shape == grid_shape:
        ns["u"] = u_arr
    elif u_arr.ndim == len(grid_shape) + 1 and u_arr.shape[1:] == grid_shape:
        # channels-first: define u0,u1,... and also u as the full array
        ns["u"] = u_arr
        for c in range(u_arr.shape[0]):
            ns[f"u{c}"] = u_arr[c]
    else:
        if raise_on_error:
            raise ValueError(f"u_final shape {u_arr.shape} not compatible with grid shape {grid_shape}")
        return None

    # Formulators may represent the same implicit relation as either F(u) or
    # F(u) = 0.  Convert only terminal-zero equations to an evaluable residual;
    # all other expressions retain their existing behavior.
    equation = eqn.strip()
    zero_relation = re.fullmatch(
        r"\s*(.+?)\s*(?:==|(?<![<>=!])=(?!=))\s*[+-]?0(?:\.0*)?(?:[eE][+-]?\d+)?\s*",
        equation,
    )
    if zero_relation is not None:
        equation = zero_relation.group(1).strip()

    # Evaluate F(...)
    try:
        eqn_py = _preprocess_expr(equation)  # reuse your preprocess
        r = eval(eqn_py, ns)
        r = np.asarray(r)
        if r.shape == ():
            r = np.full(grid_shape, r, dtype=r.dtype)
        if r.shape != grid_shape:
            r = np.broadcast_to(r, grid_shape)
        return r
    except Exception:
        if raise_on_error:
            raise
        return None
