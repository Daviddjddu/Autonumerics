"""Run one archived generated solver and save its raw output (no scoring, no warnings turned into errors)."""
import importlib.util, json, sys, time, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore"); np.seterr(all="ignore")
code, spec, plan, out = map(Path, sys.argv[1:5])
t = time.time(); m = importlib.util.spec_from_file_location("generated", code); g = importlib.util.module_from_spec(m); m.loader.exec_module(g)
s = json.loads(spec.read_text())
for k in ("analytic_solution", "analytic_solution_source_text"): s.pop(k, None)
r = g.solve_pde(s, json.loads(plan.read_text()))
save, meta = {}, {"keys": {k: (type(v).__name__) for k, v in r.items()}, "seconds": time.time() - t}
def put(name, v):
    if isinstance(v, dict):
        for k, w in v.items(): put(f"{name}.{k}", w)
    elif isinstance(v, (list, tuple)) and v and not np.isscalar(v[0]) and len({np.shape(w) for w in v}) > 1:
        for k, w in enumerate(v): put(f"{name}.{k}", w)
    elif v is not None:
        a = np.asarray(v)
        if a.dtype != object: save[name] = a
for k, v in r.items():
    if k != "residual": put(k, v)
np.savez_compressed(out, **save); out.with_suffix(".json").write_text(json.dumps(meta))
