"""Layer C written by the system itself: an LLM turns the public problem statement into a table of checks.

The LLM sees only the sanitized statement and fills a fixed JSON form (boundary data, PDE residual, conserved or
monotone integrals, bounds, region) in a small arithmetic language. It cannot write code, and the validator rejects
forms that could smuggle in a closed-form solution: every residual must differentiate a field, and known functions may
not appear inside a derivative. The harness evaluates the table on each candidate's output with finite differences.
"""

import ast
import json
import math

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import erf

FUNCTIONS = {"sin": np.sin, "cos": np.cos, "tan": np.tan, "exp": np.exp, "log": np.log, "sqrt": np.sqrt, "abs": np.abs,
             "sinh": np.sinh, "cosh": np.cosh, "tanh": np.tanh, "sech": lambda v: 1 / np.cosh(v), "erf": erf,
             "maximum": np.maximum, "minimum": np.minimum, "where": np.where}
OPERATORS = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide, ast.Pow: np.power}
COMPARE = {ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal}
DERIVATIVES = {"d": 2, "dd": 2, "dt": 1, "dtt": 1}

PROMPT = """You prepare verification checks for numerical PDE solvers. You receive a public problem statement and return a JSON table.
A program will later evaluate the table on the numerical output of many solvers. You never see any solver or output.

Do NOT derive, state or use a closed-form solution of the problem, even if you recognise one. Encode only what the
statement itself says or directly implies: the equation, the boundary data, integrals that the equation and boundary
conditions conserve or make monotone, and bounds that follow from a maximum principle.

Expression language (strings): numbers, + - * / **, comparisons, parentheses, pi, t, the coordinate names, the field names,
and the functions sin cos tan exp log sqrt abs sinh cosh tanh sech erf maximum minimum where(condition, a, b).
Combine conditions by multiplying comparisons. Substitute the numerical value of every parameter.
In equation terms and densities you may also use derivatives: d(expression, axis) is the first derivative along a coordinate
axis, dd(expression, axis) the second; nest them for higher or mixed orders; dt(expression) and dtt(expression) are time
derivatives. A derivative may contain fields, coordinates and numbers but no other function.

Return exactly these keys:
{
 "fields": [names of the returned fields, in the order given or, if not given, the order of the equations],
 "periodic_axes": [axis names],
 "region": null, or a condition on the coordinates if the domain is not the full box,
 "initial": {field: expression} or {} for steady problems,
 "boundary": [{"field": name, "kind": "dirichlet" or "neumann", "axis": name, "side": "min" or "max", "value": expression}],
     (neumann: value of the derivative along the axis; do not list periodic boundaries)
 "curved_boundary": [{"field": name, "x": expression in s, "y": expression in s, "value": expression in x, y, s}],
     (Dirichlet data on a closed curve, s from 0 to 2*pi; [] if there is none)
 "equations": [{"left": [term, ...], "right": [term, ...]}, ...],
     (one entry per equation. Copy the two sides as the statement writes them: the left terms sum to the left side, the right
      terms to the right side. Do NOT move terms across the equals sign; a program does that. Expand brackets and keep the
      terms separate. If an equation contains an unknown that is not a returned field, omit the whole equation; never drop
      a term from an equation)
 "integrals": [{"name": text, "density": expression, "kind": "conserved" or "non_increasing" or "non_decreasing", "rate": expression}],
     (integral over the domain; its initial value is computed from "initial"; rate is its constant rate of change, normally 0,
      nonzero for a known boundary flux or source. Integrate the equation over the domain and check the boundary flux and
      source terms before listing an integral. List it only if its behaviour follows for every time.)
 "bounds": [{"field": name, "min": expression or null, "max": expression or null}]
     (only bounds that follow from a maximum principle or an equivalent argument, for the interior as well as the boundary;
      null for a side without such a bound)
}
If the statement uses a symbol that it does not define, omit the entry that needs it; do not derive its value.
An omitted check is harmless; a wrong check rejects correct solvers.
A complex field is returned as two real fields, its real part followed by its imaginary part.

Example, for "u_t = 0.3*u_xx - 2*u + x*cos(t) on [0,3], u(0,t)=t, u_x(3,t)=0, u(x,0)=0":
{"fields": ["u"], "periodic_axes": [], "region": null, "initial": {"u": "0"},
 "boundary": [{"field": "u", "kind": "dirichlet", "axis": "x", "side": "min", "value": "t"},
              {"field": "u", "kind": "neumann", "axis": "x", "side": "max", "value": "0"}],
 "curved_boundary": [], "equations": [{"left": ["dt(u)"], "right": ["0.3*dd(u, x)", "-2*u", "x*cos(t)"]}],
 "integrals": [], "bounds": []}"""

REVIEW = """You review a table of verification checks that was written for a numerical PDE problem. You receive the public
problem statement and the table. Compare every entry with the statement, one by one:
- equations: does each side have the same terms, signs and coefficients as the statement, with no term missing?
- boundary and initial data: right field, side, kind and value?
- integrals: integrate the equation over the domain, include boundary flux and sources, and confirm the stated behaviour and rate.
- bounds: do they hold for the solution in the interior at every time?
Correct every error. Delete every entry that you cannot confirm. Do not add closed-form solutions.
Return the complete table in the same format. The rules under which it was written follow.

""" + PROMPT


# ---------------------------------------------------------------- validation

def tree(text):
    return ast.parse(str(text), mode="eval").body


def names_in(node):
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def calls_in(node):
    return [n.func.id for n in ast.walk(node) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]


def check_expression(text, variables, fields=()):
    """Parse one expression; `fields` nonempty means derivatives of these fields are allowed."""
    node = tree(text)
    allowed = (ast.Constant, ast.Name, ast.Load, ast.BinOp, ast.UnaryOp, ast.UAdd, ast.USub, ast.Call, ast.Compare,
               *OPERATORS, *COMPARE)
    for item in ast.walk(node):
        if not isinstance(item, allowed):
            raise ValueError(f"'{text}': {type(item).__name__} is not part of the expression language")
        if isinstance(item, ast.Constant) and (isinstance(item.value, bool) or not isinstance(item.value, (int, float))):
            raise ValueError(f"'{text}': only real numbers are allowed as constants")
        if isinstance(item, ast.Compare) and len(item.ops) != 1:
            raise ValueError(f"'{text}': write chained comparisons as a product of comparisons")
        if not isinstance(item, ast.Call):
            continue
        if not isinstance(item.func, ast.Name) or item.keywords:
            raise ValueError(f"'{text}': unsupported call")
        name = item.func.id
        if name in DERIVATIVES:
            if not fields:
                raise ValueError(f"'{text}': derivatives are not allowed here")
            if len(item.args) != DERIVATIVES[name]:
                raise ValueError(f"'{text}': wrong number of arguments in {name}")
            inner = item.args[0]
            if set(calls_in(inner)) - set(DERIVATIVES):
                raise ValueError(f"'{text}': a derivative may contain only fields, coordinates and numbers")
            if not names_in(inner) & set(fields):
                raise ValueError(f"'{text}': a derivative must contain a field")
        elif name not in FUNCTIONS:
            raise ValueError(f"'{text}': unknown function {name}")
    unknown = names_in(node) - set(variables) - set(fields) - set(FUNCTIONS) - set(DERIVATIVES) - {"pi"}
    if unknown:
        raise ValueError(f"'{text}': unknown names {sorted(unknown)}")
    return node


KEYS = {"fields", "periodic_axes", "region", "initial", "boundary", "curved_boundary", "residual", "integrals", "bounds"}


def move_terms(raw):
    """Replace 'equations' (left and right side as written) by 'residual' (terms that sum to zero)."""
    if not isinstance(raw, dict) or set(raw) != (KEYS - {"residual"}) | {"equations"}:
        raise ValueError(f"Return exactly the keys {sorted((KEYS - {'residual'}) | {'equations'})}")
    residual = []
    for item in raw["equations"]:
        if not isinstance(item, dict) or set(item) != {"left", "right"} or not isinstance(item["left"], list) or not isinstance(item["right"], list):
            raise ValueError("each equation needs exactly the lists 'left' and 'right'")
        zero = lambda term: isinstance(tree(term), ast.Constant) and tree(term).value == 0
        residual.append([str(t) for t in item["left"] if not zero(t)] + [f"-({t})" for t in item["right"] if not zero(t)])
    return {**{k: v for k, v in raw.items() if k != "equations"}, "residual": residual}


def validate(table, axes, field_count, time_dependent, fields=None):
    if not isinstance(table, dict) or set(table) != KEYS:
        raise ValueError(f"Return exactly the keys {sorted(KEYS)}")
    names = table["fields"]
    if len(names) != field_count or len(set(names)) != field_count or (fields and list(names) != list(fields)):
        raise ValueError(f"fields must list the {field_count} returned fields {fields or ''}")
    if set(names) & (set(axes) | {"t", "s", "pi"} | set(FUNCTIONS) | set(DERIVATIVES)):
        raise ValueError("field names must differ from coordinates, t, s, pi and function names")
    space, clock = set(axes), {"t"} if time_dependent else set()
    if not set(table["periodic_axes"]) <= space:
        raise ValueError("periodic_axes must be coordinate names")
    if table["region"] is not None:
        check_expression(table["region"], space)
    for name, text in table["initial"].items():
        if name not in names:
            raise ValueError(f"initial: unknown field {name}")
        check_expression(text, space)
    for item in table["boundary"]:
        if (item["field"] not in names or item["kind"] not in ("dirichlet", "neumann") or item["axis"] not in axes
                or item["side"] not in ("min", "max")):
            raise ValueError(f"invalid boundary entry {item}")
        check_expression(item["value"], (space - {item["axis"]}) | clock)
    for item in table["curved_boundary"]:
        if len(axes) != 2 or item["field"] not in names:
            raise ValueError("curved_boundary needs a two-dimensional problem and a returned field")
        check_expression(item["x"], {"s"})
        check_expression(item["y"], {"s"})
        check_expression(item["value"], space | {"s"} | clock)
    for group in table["residual"]:
        used = set()
        for term in group:
            used |= set(calls_in(check_expression(term, space | clock, names)))
        if not used & set(DERIVATIVES):
            raise ValueError(f"residual {group} contains no derivative of a field, so it is not the differential equation")
        if used & {"dt", "dtt"} and not time_dependent:
            raise ValueError("time derivative in a steady problem")
    for item in table["integrals"]:
        if item["kind"] not in ("conserved", "non_increasing", "non_decreasing"):
            raise ValueError(f"invalid integral kind {item['kind']}")
        node = check_expression(item["density"], space, names)
        if not names_in(node) & set(names) or set(calls_in(node)) & {"dt", "dtt"}:
            raise ValueError("an integral density must contain a field and no time derivative")
        check_expression(item.get("rate") or "0", set())
        if set(table["initial"]) != set(names):
            raise ValueError("integrals need the initial value of every field; for a steady problem return no integrals")
    for item in table["bounds"]:
        if item["field"] not in names:
            raise ValueError("bounds: unknown field")
        for side in ("min", "max"):
            if item[side] is not None:
                check_expression(item[side], set())
    if not table["residual"] and not table["boundary"] and not table["integrals"]:
        raise ValueError("the table contains no check")
    return table


# ---------------------------------------------------------------- evaluation

def derivative(values, axis, index, order):
    """Three-point formula on a possibly non-uniform grid; end points become NaN, so nested stencils trim themselves."""
    v = np.moveaxis(np.asarray(values, float), index, -1)
    left, right = np.diff(axis)[:-1], np.diff(axis)[1:]
    out = np.full(v.shape, np.nan)
    a, b, c = v[..., :-2], v[..., 1:-1], v[..., 2:]
    if order == 1:
        out[..., 1:-1] = (c * left**2 - a * right**2 + b * (right**2 - left**2)) / (left * right * (left + right))
    else:
        out[..., 1:-1] = 2 * (a * right - b * (left + right) + c * left) / (left * right * (left + right))
    return np.moveaxis(out, -1, index)


class Evaluator:
    """levels: list of {field: array} at T, T-delta, T-2*delta on the same grid."""

    def __init__(self, names, axes, levels, time=None, delta=None, extra=None):
        self.names, self.axes, self.levels, self.time, self.delta = names, axes, levels, time, delta
        grids = np.meshgrid(*axes, indexing="ij") if axes else []
        self.known = {**dict(zip(names, grids)), **(extra or {})}

    def __call__(self, text):
        return self.value(tree(text), 0)

    def value(self, node, level):
        if isinstance(node, ast.Constant):
            return float(node.value)
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return math.pi
            if node.id == "t" and self.time is not None:
                return self.time - level * (self.delta or 0)
            if node.id in self.known:
                return self.known[node.id]
            if node.id not in self.levels[level]:
                raise LookupError(f"field {node.id} was not returned")
            return self.levels[level][node.id]
        if isinstance(node, ast.UnaryOp):
            value = self.value(node.operand, level)
            return np.negative(value) if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            return OPERATORS[type(node.op)](self.value(node.left, level), self.value(node.right, level))
        if isinstance(node, ast.Compare):
            return COMPARE[type(node.ops[0])](self.value(node.left, level), self.value(node.comparators[0], level))
        name = node.func.id
        if name in ("d", "dd"):
            index = self.names.index(node.args[1].id)
            inner = np.broadcast_to(self.value(node.args[0], level), tuple(len(a) for a in self.axes))
            return derivative(inner, self.axes[index], index, 1 if name == "d" else 2)
        if name in ("dt", "dtt"):
            if level or len(self.levels) < 3:
                raise LookupError("runs at two earlier times are not available")
            now, before, earlier = (self.value(node.args[0], k) for k in range(3))
            if name == "dt":
                return (3 * now - 4 * before + earlier) / (2 * self.delta)
            return (now - 2 * before + earlier) / self.delta**2
        arguments = [self.value(a, level) for a in node.args]
        if name == "where":
            arguments[0] = np.asarray(arguments[0], bool)
        return FUNCTIONS[name](*arguments)


def region_mask(table, names):
    if table["region"] is None:
        return None

    def mask(*grids):
        inside = Evaluator(names, [], [{}], extra=dict(zip(names, grids)))(table["region"])
        return np.array(np.broadcast_to(np.asarray(inside, bool), np.shape(grids[0])))
    return mask


def quadrature(axes, names, periodic):
    weights = np.ones(tuple(len(a) for a in axes))
    for i, (axis, name) in enumerate(zip(axes, names)):
        gaps = np.diff(axis)
        w = np.r_[gaps[0]/2, (gaps[:-1]+gaps[1:])/2, gaps[-1]/2]
        if name in periodic and np.ptp(gaps) < 1e-6 * gaps.max():
            w = np.full(len(axis), (axis[-1] - axis[0] + gaps.mean()) / len(axis))
        weights = weights * w.reshape(tuple(-1 if j == i else 1 for j in range(len(axes))))
    return weights


def rms(values, mask):
    return float(np.sqrt(np.mean(np.broadcast_to(values, mask.shape)[mask]**2)))


def uses_time(table):
    return any(set(calls_in(tree(term))) & {"dt", "dtt"} for group in table["residual"] for term in group)


def boundary_checks(table, names, bounds, axes, current, scale, time, skipped):
    report = {}
    for item in table["boundary"]:
        index, low = names.index(item["axis"]), item["side"] == "min"
        label = f"{item['kind']}_{item['field']}_{item['axis']}_{item['side']}"
        if item["field"] not in current:
            skipped.append(label)
            continue
        u, axis = current[item["field"]], axes[index]
        first, second, third = (0, 1, 2) if low else (-1, -2, -3)
        others = {}
        if len(axes) > 1:
            rest = [i for i in range(len(axes)) if i != index]
            others = dict(zip([names[i] for i in rest], np.meshgrid(*[axes[i] for i in rest], indexing="ij")))
        target = Evaluator(names, [], [{}], time, extra=others)(item["value"])
        near, far = np.take(u, first, axis=index), np.take(u, second, axis=index)
        if item["kind"] == "dirichlet":
            limit = bounds[item["axis"]][0 if low else 1]
            limit = axis[first] if limit is None else limit
            edge = near + (far - near) * (limit - axis[first]) / (axis[second] - axis[first])
            report[label + "_max_mismatch_over_field_scale"] = float(np.max(np.abs(edge - target))) / scale[item["field"]]
        else:
            last = np.take(u, third, axis=index)
            h1, h2 = axis[second] - axis[first], axis[third] - axis[first]
            slope = (near * (h1**2 - h2**2) + far * h2**2 - last * h1**2) / (h1 * h2 * (h2 - h1))
            steepest = float(np.max(np.abs(np.gradient(u, axis, axis=index)))) or 1e-12
            report[label + "_max_mismatch_over_max_gradient"] = float(np.max(np.abs(slope - target))) / steepest
    for number, item in enumerate(table["curved_boundary"], 1):
        if item["field"] not in current:
            skipped.append(f"curve_{number}")
            continue
        s = np.linspace(0, 2 * np.pi, 721)[:-1]
        x, y = (np.broadcast_to(Evaluator(names, [], [{}], time, extra={"s": s})(item[k]), s.shape) for k in ("x", "y"))
        target = Evaluator(names, [], [{}], time, extra={"s": s, names[0]: x, names[1]: y})(item["value"])
        interpolate = RegularGridInterpolator(tuple(axes), current[item["field"]], bounds_error=False, fill_value=None)
        mismatch = float(np.max(np.abs(interpolate(np.column_stack([x, y])) - target)))
        report[f"dirichlet_{item['field']}_curve_{number}_max_mismatch_over_field_scale"] = mismatch / scale[item["field"]]
    return report


def residual_checks(table, names, axes, current, inside, time, earlier, delta, skipped):
    grids = np.meshgrid(*axes, indexing="ij")
    levels = [{f: np.where(inside, v, np.nan) for f, v in current.items()}]
    for stack, other in earlier or []:
        same = all(len(p) == len(q) and np.allclose(p, q, rtol=1e-9, atol=1e-12) for p, q in zip(axes, other))
        level = {}
        for i, f in enumerate(current):
            v = stack[i]
            if not same:
                v = RegularGridInterpolator(tuple(other), v, bounds_error=False, fill_value=np.nan)(np.stack(grids, -1))
            level[f] = np.where(inside, v, np.nan)
        levels.append(level)
    run, report, sizes = Evaluator(names, axes, levels, time, delta), {}, {}
    for number, group in enumerate(table["residual"], 1):
        try:
            terms = [np.broadcast_to(run(term), inside.shape) for term in group]
        except LookupError as error:
            skipped.append(f"equation_{number}: {error}")
            continue
        usable = np.all([np.isfinite(term) for term in terms], axis=0)
        if usable.sum() < 5:
            skipped.append(f"equation_{number}: too few grid points for the stencil")
            continue
        value = rms(sum(terms), usable)
        sizes[f"equation_{number}"] = size = sum(rms(term, usable) for term in terms)
        report[f"equation_{number}"] = {"rms_residual": value, "term_balanced_relative_residual": value / (size or 1e-300)}
    for name, size in sizes.items():  # an equation of a system whose terms all vanish has no meaningful ratio
        if size < 1e-10 * max(sizes.values()):
            report[name].update(term_balanced_relative_residual=0.0, note="all terms vanish to rounding error")
    return report


def integral_checks(table, names, bounds, axes, current, inside, region, start, time, skipped):
    if any(b is None for name in names for b in bounds[name]):
        skipped.append("integrals: moving domain")
        return {}
    count = {1: 20001, 2: 801, 3: 81}.get(len(names), 11)
    fine = [np.linspace(*bounds[name], count) for name in names]
    shape = (count,) * len(names)
    base = Evaluator(names, fine, [{}])
    initial = {f: np.array(np.broadcast_to(base(text), shape), float) for f, text in table["initial"].items()}
    fine_inside = region(*np.meshgrid(*fine, indexing="ij")) if region else np.ones(shape, bool)
    measure, own = quadrature(fine, names, ()), quadrature(axes, names, table["periodic_axes"])
    report = {}
    for item in table["integrals"]:
        try:
            first = np.nan_to_num(np.broadcast_to(Evaluator(names, fine, [initial])(item["density"]), shape))
            last = np.nan_to_num(np.broadcast_to(Evaluator(names, axes, [current])(item["density"]), inside.shape))
        except LookupError as error:
            skipped.append(f"{item['name']}: {error}")
            continue
        size = float(np.sum((np.abs(first) * measure)[fine_inside])) or 1e-300
        rate = float(Evaluator(names, [], [{}])(item.get("rate") or "0"))
        expected = float(np.sum((first * measure)[fine_inside])) + rate * (time - start)
        observed = float(np.sum((last * own)[inside]))
        report[item["name"]] = {"expected_behaviour": item["kind"], "value_implied_by_initial_data": expected,
                                "observed_at_output_time": observed, "change_over_initial_magnitude": (observed - expected) / size}
    return report


def evaluate(table, names, bounds, stack, axes, start=None, time=None, earlier=None, delta=None):
    """Raw value of every check. stack: fields first. earlier: [(stack, axes)] at T-delta and T-2*delta."""
    fields = table["fields"]
    current = {f: np.asarray(stack[i], float) for i, f in enumerate(fields) if i < len(stack)}
    scale = {f: max(float(np.max(np.abs(v))), 1e-12) for f, v in current.items()}
    region = region_mask(table, names)
    inside = region(*np.meshgrid(*axes, indexing="ij")) if region else np.ones(stack.shape[1:], bool)
    report, skipped = {"status": "computed"}, []
    if len(current) < len(fields):
        report["fields_not_returned"] = fields[len(current):]
    with np.errstate(all="ignore"):
        boundary = boundary_checks(table, names, bounds, axes, current, scale, time, skipped)
        residual = residual_checks(table, names, axes, current, inside, time, earlier, delta, skipped)
        integrals = integral_checks(table, names, bounds, axes, current, inside, region, start, time, skipped) if table["integrals"] else {}
    limits = {}
    for item in table["bounds"]:
        if item["field"] not in current:
            continue
        low, high = (None if item[k] is None else float(Evaluator(names, [], [{}])(item[k])) for k in ("min", "max"))
        seen = current[item["field"]][inside]
        smallest, largest = float(seen.min()), float(seen.max())
        excursion = max(0.0, low - smallest if low is not None else 0.0, largest - high if high is not None else 0.0)
        limits[item["field"]] = {"allowed_interval": [low, high], "observed_min": smallest, "observed_max": largest,
                                 "excursion_over_field_scale": excursion / scale[item["field"]]}
    for name, part in (("boundary_conditions", boundary), ("pde_residual", residual),
                       ("conservation_and_dissipation", integrals), ("solution_bounds", limits)):
        if part:
            report[name] = part
    if skipped:
        report["not_evaluated"] = skipped
    return report


# ---------------------------------------------------------------- generation

def generate(statement, axes, bounds, field_count, times, call, fields=None, attempts=4):
    """call(messages) -> reply text. Two steps: write the table, then review it against the statement in a fresh context.

    Only format errors are fed back. Returns a record with the final table (None if no draft was valid)."""
    moving = any(b is None for name in axes for b in bounds[name])
    user = {"problem_statement": statement, "coordinate_names": axes, "number_of_returned_fields": field_count,
            "time_dependent": times is not None}
    if fields:
        user["fields_in_returned_order"] = fields

    def ask(system, content):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(content, ensure_ascii=False)}]
        rejected, history = [], []
        for _ in range(attempts):
            text = call(messages + history)
            try:
                raw = json.loads(text)
                table = validate(move_terms(raw), axes, field_count, times is not None, fields)
                box = {a: (0.0, 1.0) if moving else tuple(bounds[a]) for a in axes}
                grid = [np.linspace(*box[a], 17 if len(axes) < 4 else 9) for a in axes]
                field = 1 + .1 * np.random.default_rng(0).random((field_count, *(len(a) for a in grid)))
                start, end = times or (None, None)
                evaluate(table, axes, bounds, field, grid, start, end, [(field, grid)] * 2 if times else None, .02)
                return raw, table, rejected
            except (ValueError, KeyError, TypeError, SyntaxError, AttributeError, LookupError) as error:
                rejected.append({"reply": text, "error": f"{type(error).__name__}: {error}"[:400]})
                history = [{"role": "assistant", "content": text},
                           {"role": "user", "content": f"Rejected: {str(error)[:400]}. Return the complete corrected table."}]
        return None, None, rejected
    draft, draft_table, rejected = ask(PROMPT, user)
    if draft is None:
        return {"table": None, "draft": None, "reviewed": None, "rejected_replies": rejected, "rejected_reviews": []}
    reviewed, table, rejected_reviews = ask(REVIEW, {**user, "table": draft})
    return {"table": table or draft_table, "draft": draft, "reviewed": reviewed, "rejected_replies": rejected,
            "rejected_reviews": rejected_reviews}
