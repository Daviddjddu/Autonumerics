"""Held-out test of the automatic layer C: 19 hard problems that were not used while its prompt was developed.

Prompt and code of auto_checks.py are used unchanged. The reference equations below were written before any table was
generated. They are never shown to the LLM; `check` compares each generated equation with them symbolically.

  python auto_checks_holdout.py test                    # offline
  python auto_checks_holdout.py generate --workers 6    # API, about 1 USD
  python auto_checks_holdout.py check                   # local
"""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile

import sympy as sp

import auto_checks as auto
import auto_selector as main_script
from case_protocol import PUBLIC, catalog
from matched_budget import runner

OUT = Path(__file__).resolve().parent / "runs/auto_layer_c_holdout"
PI = math.pi
EULER1, EULER2 = ["rho", "u", "p"], ["rho", "u", "v", "p"]
UNIT, WIDE = [0, 1], [-1, 1]
PROBLEMS = {  # axes with bounds, time interval, returned fields
    "laplace_2d_lshape_reentrant_singularity": ({"x": WIDE, "y": WIDE}, None, ["u"]),
    "euler_1d_sod_shock_tube": ({"x": UNIT}, (0, .2), EULER1),
    "euler_1d_shu_osher": ({"x": [-5, 5]}, (0, 1.8), EULER1),
    "euler_2d_double_mach_reflection": ({"x": [0, 4], "y": UNIT}, (0, .2), EULER2),
    "kuramoto_sivashinsky_1d_longtime": ({"x": [0, 32 * PI]}, (0, 100), ["u"]),
    "poisson_2d_slit_domain_crack_tip": ({"x": WIDE, "y": WIDE}, None, ["u"]),
    "biharmonic_2d_lshape_clamped_manufactured": ({"x": WIDE, "y": WIDE}, None, ["u"]),
    "helmholtz_2d_annulus_high_frequency": ({"x": WIDE, "y": WIDE}, None, ["u"]),
    "advection_2d_zalesak_disk_rotation": ({"x": UNIT, "y": UNIT}, (0, 2 * PI), ["phi"]),
    "euler_1d_leblanc_extreme_shock_tube": ({"x": [0, 9]}, (0, .06), EULER1),
    "buckley_leverett_1d_sharp_front": ({"x": UNIT}, (0, .5), ["S"]),
    "conservation_law_1d_nonconvex_flux": ({"x": WIDE}, (0, .4), ["u"]),
    "eikonal_2d_point_source_obstacle": ({"x": UNIT, "y": UNIT}, None, ["u"]),
    "mhd_1d_brio_wu_shock_tube": ({"x": UNIT}, (0, .1), ["rho", "u", "v", "w", "p", "B_y", "B_z"]),
    "mhd_2d_orszag_tang_vortex": ({"x": UNIT, "y": UNIT}, (0, .5), ["rho", "u", "v", "p", "B_x", "B_y"]),
    "allen_cahn_2d_small_epsilon_metastable": ({"x": WIDE, "y": WIDE}, (0, .2), ["u"]),
    "cahn_hilliard_2d_spinodal_decomposition": ({"x": UNIT, "y": UNIT}, (0, .05), ["u"]),
    "gray_scott_2d_spot_splitting": ({"x": UNIT, "y": UNIT}, (0, 4000), ["u", "v"]),
    "fisher_kpp_1d_stiff_front": ({"x": UNIT}, (0, .2), ["u"]),
}
PUBLIC_TEXT = {  # statements whose catalogue text contains the solution, restated with the data only
    "laplace_2d_lshape_reentrant_singularity": """Solve the 2D Laplace equation -Delta u = 0 on the L-shaped domain
Omega = (-1,1)^2 minus ([0,1] x [-1,0]).
Use Dirichlet boundary data g = r^(2/3)*sin((2/3)*theta) on the whole boundary, where (r,theta) are polar
coordinates centered at the re-entrant corner (0,0), with theta in [0, 3*pi/2].""",
    "poisson_2d_slit_domain_crack_tip": """Solve the 2D Poisson equation -Delta u = 0 on the slit domain
Omega = { (x,y) : -1 < x < 1, -1 < y < 1 } \\ { (x,0) : 0 <= x < 1 }.
The removed line segment is an internal boundary slit, with crack tip at (0,0).
Use Dirichlet boundary data g = r^(1/2)*sin(theta/2) on the outer square boundary and on both sides of the slit,
with polar coordinates centered at the crack tip and theta in [0,2*pi), measured from the positive x-axis.""",
    "biharmonic_2d_lshape_clamped_manufactured": """Solve the 2D biharmonic equation Delta^2 u = f on the L-shaped domain
Omega = (-1,1)^2 minus ([0,1] x [-1,0]).
Use clamped boundary conditions u = 0 and du/dn = 0 on the entire boundary.
Use the forcing
f(x,y) = (360*x^2-48)*y^2*(y^2-1)^2
       + 2*(30*x^4-24*x^2+2)*(30*y^4-24*y^2+2)
       + (360*y^2-48)*x^2*(x^2-1)^2.""",
    "helmholtz_2d_annulus_high_frequency": PUBLIC["helmholtz_2d_annulus_high_frequency"],
}


def lap(u):
    return f"dd({u},x)+dd({u},y)"


def euler1(gamma):
    energy = f"(p/({gamma}-1)+0.5*rho*u**2)"
    return ["dt(rho)+d(rho*u,x)", "dt(rho*u)+d(rho*u**2+p,x)", f"dt({energy})+d(u*({energy}+p),x)"]


E2 = "(p/0.4+0.5*rho*(u**2+v**2))"
PT1, PT2 = "(p+0.5*(0.75**2+B_y**2+B_z**2))", "(p+0.5*(B_x**2+B_y**2))"
M1 = "(p/(2-1)+0.5*rho*(u**2+v**2+w**2)+0.5*(0.75**2+B_y**2+B_z**2))"
M2 = "(p/(5/3-1)+0.5*rho*(u**2+v**2)+0.5*(B_x**2+B_y**2))"
DOT1, DOT2 = "(0.75*u+B_y*v+B_z*w)", "(B_x*u+B_y*v)"
FORCE = "((360*x**2-48)*y**2*(y**2-1)**2+2*(30*x**4-24*x**2+2)*(30*y**4-24*y**2+2)+(360*y**2-48)*x**2*(x**2-1)**2)"
REFERENCE = {
    "laplace_2d_lshape_reentrant_singularity": [lap("u")],
    "euler_1d_sod_shock_tube": euler1("1.4"),
    "euler_1d_shu_osher": euler1("1.4"),
    "euler_1d_leblanc_extreme_shock_tube": euler1("(5/3)"),
    "euler_2d_double_mach_reflection": [
        "dt(rho)+d(rho*u,x)+d(rho*v,y)", "dt(rho*u)+d(rho*u**2+p,x)+d(rho*u*v,y)", "dt(rho*v)+d(rho*u*v,x)+d(rho*v**2+p,y)",
        f"dt({E2})+d(u*({E2}+p),x)+d(v*({E2}+p),y)"],
    "kuramoto_sivashinsky_1d_longtime": ["dt(u)+u*d(u,x)+dd(u,x)+dd(dd(u,x),x)"],
    "poisson_2d_slit_domain_crack_tip": [lap("u")],
    "biharmonic_2d_lshape_clamped_manufactured": [f"dd(dd(u,x),x)+2*dd(dd(u,x),y)+dd(dd(u,y),y)-{FORCE}"],
    "helmholtz_2d_annulus_high_frequency": [lap("u") + "+900*u"],
    "advection_2d_zalesak_disk_rotation": ["dt(phi)-(y-0.5)*d(phi,x)+(x-0.5)*d(phi,y)"],
    "buckley_leverett_1d_sharp_front": ["dt(S)+d(S**2/(S**2+0.5*(1-S)**2),x)"],
    "conservation_law_1d_nonconvex_flux": ["dt(u)+d(u**2*(1-u)**2,x)"],
    "eikonal_2d_point_source_obstacle": ["d(u,x)**2+d(u,y)**2-1"],
    "mhd_1d_brio_wu_shock_tube": [
        "dt(rho)+d(rho*u,x)", f"dt(rho*u)+d(rho*u**2+{PT1},x)", "dt(rho*v)+d(rho*u*v-0.75*B_y,x)", "dt(rho*w)+d(rho*u*w-0.75*B_z,x)",
        "dt(B_y)+d(B_y*u-0.75*v,x)", "dt(B_z)+d(B_z*u-0.75*w,x)", f"dt({M1})+d(u*({M1}+{PT1})-0.75*{DOT1},x)"],
    "mhd_2d_orszag_tang_vortex": [
        "dt(rho)+d(rho*u,x)+d(rho*v,y)", f"dt(rho*u)+d(rho*u**2+{PT2}-B_x**2,x)+d(rho*u*v-B_x*B_y,y)",
        f"dt(rho*v)+d(rho*u*v-B_x*B_y,x)+d(rho*v**2+{PT2}-B_y**2,y)", "dt(B_x)+d(v*B_x-u*B_y,y)", "dt(B_y)+d(u*B_y-v*B_x,x)",
        f"dt({M2})+d(u*({M2}+{PT2})-B_x*{DOT2},x)+d(v*({M2}+{PT2})-B_y*{DOT2},y)", "d(B_x,x)+d(B_y,y)"],
    "allen_cahn_2d_small_epsilon_metastable": [f"dt(u)-0.01**2*({lap('u')})+u**3-u"],
    "cahn_hilliard_2d_spinodal_decomposition": [
        "dt(u)+0.02**2*(dd(dd(u,x),x)+2*dd(dd(u,x),y)+dd(dd(u,y),y))-dd(u**3-u,x)-dd(u**3-u,y)"],
    "gray_scott_2d_spot_splitting": [f"dt(u)-2e-5*({lap('u')})+u*v**2-0.04*(1-u)", f"dt(v)-1e-5*({lap('v')})-u*v**2+0.1*v"],
    "fisher_kpp_1d_stiff_front": ["dt(u)-1e-4*dd(u,x)-100*u*(1-u)"],
}


def statement(problem):
    axes, times, fields = PROBLEMS[problem]
    text = PUBLIC_TEXT.get(problem)
    if text is None:
        lines = catalog()[problem]["description"].splitlines()
        stop = next((i for i, line in enumerate(lines) if line.strip().startswith(
            ("Analytic solution", "Reference solution", "No analytic solution", "After one full rotation"))), len(lines))
        text = "\n".join(lines[:stop]).strip()
    return {"description": text, "axes": list(axes), "bounds": {k: list(v) for k, v in axes.items()},
            "periodic": "periodic" in text.lower(), "initial_time": times[0] if times else None,
            "target_time": times[1] if times else None, "field_order": fields}


# ------------------------------------------------------------------ symbolic comparison

FUNCTIONS = {"sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs,
             "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "sech": sp.sech, "erf": sp.erf}
OPERATORS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
             ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a**b}
TIME = sp.Symbol("t")


def symbolic(text, axes, fields):
    names = {a: sp.Symbol(a) for a in axes}
    known = {**names, "t": TIME, "pi": sp.pi, **{f: sp.Function(f)(*names.values(), TIME) for f in fields}}

    def go(node):
        if isinstance(node, ast.Constant):
            return sp.Rational(repr(node.value)) if isinstance(node.value, float) else sp.Integer(node.value)
        if isinstance(node, ast.Name):
            return known[node.id]
        if isinstance(node, ast.UnaryOp):
            return -go(node.operand) if isinstance(node.op, ast.USub) else go(node.operand)
        if isinstance(node, ast.BinOp):
            return OPERATORS[type(node.op)](go(node.left), go(node.right))
        name = node.func.id
        if name in ("d", "dd"):
            return sp.diff(go(node.args[0]), names[node.args[1].id], 1 if name == "d" else 2)
        if name in ("dt", "dtt"):
            return sp.diff(go(node.args[0]), TIME, 1 if name == "dt" else 2)
        return FUNCTIONS[name](*(go(a) for a in node.args))
    return go(auto.tree(text))


def derivatives(expression):
    return expression.atoms(sp.Derivative)


def verdicts(problem, groups):
    """Does each generated equation hold at a point for all fields that satisfy the reference equations there?

    Field values and derivatives are drawn at random over five orders of magnitude, except those fixed by the reference
    equations, so a wrong small coefficient is detected. Equivalent forms (primitive or conservative) are accepted."""
    axes, _, fields = PROBLEMS[problem]
    reference = [symbolic(text, axes, fields) for text in REFERENCE[problem]]
    unknown = sorted({f for r in reference for f in derivatives(r) if TIME in f.variables}, key=str)
    for r in reference:  # an equation without time derivative fixes one spatial derivative
        if not any(TIME in f.variables for f in derivatives(r)):
            unknown.append(sorted(derivatives(r), key=str)[0])
    dummies = sp.symbols(f"q0:{len(unknown)}")
    answers = []
    for group in groups:
        try:
            terms = [symbolic(term, axes, fields) for term in group]
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            answers.append(f"not comparable: {type(error).__name__} {error}")
            continue
        parts = [part for term in terms for part in sp.Add.make_args(sp.expand(term, deep=False))]
        everything, worst, draw = [*reference, *terms], 0.0, random.Random(1)
        for _ in range(8):
            number = lambda low, high: sp.Float(draw.uniform(low, high), 60)
            free = sorted({f for e in everything for f in derivatives(e)} - set(unknown), key=str)
            slots = {**dict(zip(unknown, dummies)), **{f: draw.choice((-1, 1)) * 10**number(-1, 4) for f in free}}
            values = {f: number(.3, 2) for f in sorted({f for e in everything for f in e.atoms(sp.core.function.AppliedUndef)}, key=str)}
            points = {s: number(.1, .9) for s in sorted({s for e in everything for s in e.free_symbols}, key=str)}
            place = lambda e: e.xreplace(slots).xreplace(values).xreplace(points)
            solution = sp.solve([place(r) for r in reference], dummies, dict=True)[-1]
            numbers = [complex(sp.N(place(e).xreplace(solution), 40)) for e in parts]
            exact = complex(sp.N(sum(place(e).xreplace(solution) for e in terms), 40))
            worst = max(worst, abs(exact) / (max(map(abs, numbers), default=0) or 1))
        answers.append("correct" if worst < 1e-9 else f"WRONG ({worst:.0e})")
    return answers


# ------------------------------------------------------------------ commands

def generate(workers, provider, repeats=3):
    call_api = main_script.patient(provider)

    def one(job):
        repeat, problem = job
        path = OUT / "tables" / f"{problem}__r{repeat}.json"
        if path.is_file():
            return path.stem, "existing"
        task, usage = statement(problem), []

        def call(messages):
            data = call_api({"model": main_script.MODEL, "temperature": 0.0 if repeat == 1 else 0.7, "max_tokens": 3000,
                             "response_format": {"type": "json_object"}, "messages": messages})
            usage.append(data["usage"])
            return data["choices"][0]["message"]["content"]
        axes, times, fields = PROBLEMS[problem]
        record = auto.generate(task, list(axes), task["bounds"], len(fields), times, call, fields)
        path.parent.mkdir(parents=True, exist_ok=True)
        runner.save_json(path, {"problem": problem, **record, "usage": usage, "model": main_script.MODEL,
                                "auto_checks_sha256": hashlib.sha256(Path(auto.__file__).read_bytes()).hexdigest()})
        return path.stem, "valid" if record["table"] else "NO VALID TABLE"
    with ThreadPoolExecutor(workers) as pool:
        for result in pool.map(one, [(r, p) for r in range(1, repeats + 1) for p in PROBLEMS]):
            print(*result, flush=True)


def check():
    total, bad = {}, []
    for path in sorted((OUT / "tables").glob("*.json"), key=lambda p: (p.stem.rsplit("__r", 1)[1], p.stem)):
        record = json.loads(path.read_text())
        problem, repeat = path.stem.rsplit("__r", 1)
        found = verdicts(problem, record["table"]["residual"]) if record["table"] else ["no valid table"]
        good = bool(found) and all(v == "correct" for v in found)
        total.setdefault(repeat, []).append(good)
        bad += [] if good else [path.stem]
        print(f"r{repeat} {problem:44s} {len(found)} listed, {len(REFERENCE[problem])} in reference  "
              f"{'all correct' if good else found or 'no equation listed'}", flush=True)
    print({f"repeat {r}": f"{sum(v)}/{len(v)} tables with only correct equations" for r, v in total.items()})
    return bad


def test():
    global OUT
    for problem, equations in REFERENCE.items():
        axes, _, fields = PROBLEMS[problem]
        for text in equations:
            auto.check_expression(text, set(axes) | {"t"}, fields)
        text = json.dumps(statement(problem)).lower()
        assert not any(w in text for w in ("analytic", "exact solution", "reference solution")), problem
    wrong = {
        "fisher_kpp_1d_stiff_front": ["dt(u)-2e-4*dd(u,x)-100*u*(1-u)"],
        "cahn_hilliard_2d_spinodal_decomposition": [REFERENCE["cahn_hilliard_2d_spinodal_decomposition"][0].replace("+0.02**2", "-0.02**2")],
        "gray_scott_2d_spot_splitting": [REFERENCE["gray_scott_2d_spot_splitting"][0].replace("2e-5", "1e-5")],
        "euler_1d_sod_shock_tube": ["dt(rho*u)+d(rho*u**2,x)"],
        "mhd_1d_brio_wu_shock_tube": ["dt(B_y)+d(B_y*u+0.75*v,x)"],
        "laplace_2d_lshape_reentrant_singularity": ["dd(u,x)-dd(u,y)"],
    }
    for problem, group in wrong.items():
        assert verdicts(problem, [group])[0].startswith("WRONG"), problem
    primitive = [["dt(p)", "u*d(p,x)", "1.4*p*d(u,x)"], ["dt(u)", "u*d(u,x)", "d(p,x)/rho"]]
    assert verdicts("euler_1d_sod_shock_tube", primitive) == ["correct"] * 2

    def provider(payload):
        user = json.loads(payload["messages"][1]["content"])
        problem = next(p for p in PROBLEMS if statement(p) == user["problem_statement"])
        table = {"fields": PROBLEMS[problem][2], "periodic_axes": [], "region": None, "initial": {}, "boundary": [], "curved_boundary": [],
                 "equations": [{"left": [e], "right": []} for e in REFERENCE[problem]], "integrals": [], "bounds": []}
        return {"choices": [{"message": {"content": json.dumps(table)}}], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}, "mock"
    with tempfile.TemporaryDirectory() as temporary:
        real, OUT = OUT, Path(temporary)
        generate(4, provider, 1)
        assert check() == [], "the reference equations must be judged correct"
        OUT = real
    print("Held-out test script passed offline.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("test", "generate", "check"))
    parser.add_argument("--workers", type=int, default=6)
    options = parser.parse_args()
    if options.command == "test":
        test()
    elif options.command == "check":
        check()
    elif not os.environ.get("OPENAI_API_KEY"):
        sys.exit("Configure OPENAI_API_KEY first")
    else:
        generate(options.workers, runner.request_provider)
