#!/usr/bin/env python3
"""Build the frozen 200-problem release catalog.

The release contains the exact 24 canonical and 25 hard evaluation
specifications plus 151 retained entries from the unpublished pre-release
catalog. Selection is specification-driven and does not read experiment
accuracy, runtime, selection, or pass/fail results.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

BENCHMARK_VERSION = "1.0.0"
FROZEN_DATE = "2026-07-29"

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "benchmarks"
PROVENANCE_DIR = BENCHMARK_DIR / "provenance"
PIPELINE_DIR = ROOT / "implementation" / "main_pipeline"

SOURCE_PATH = PROVENANCE_DIR / "pre_release_benchmarks_all200.json"
OUTPUT_PATH = BENCHMARK_DIR / "benchmark_200_v1.json"
MANIFEST_PATH = BENCHMARK_DIR / "benchmark_200_v1_manifest.json"
PYTHON_ENTRYPOINT_PATH = BENCHMARK_DIR / "Benchmark-200.py"

# Each evaluated specification is linked to its closest canonical equation
# template in the unpublished catalog. Multiple harder instances may share one
# parent template.
PARENT_LEGACY_ID: dict[str, int] = {
    "advection_2d_periodic_sin": 3,
    "allen_cahn_1d_stationary_tanh": 33,
    "biharmonic_2d_dirichlet_sin_sin": 9,
    "convection_diffusion_2d_periodic_mode": 4,
    "euler_1d_linear_acoustics": 13,
    "heat_1d_neumann_cosine": 1,
    "heat_2d_dirichlet_sin_sin": 1,
    "helmholtz_2d_dirichlet_sin_sin": 8,
    "helmholtz_5d_dirichlet_prod_sin": 8,
    "kdv_1d_soliton": 68,
    "laplace_2d_dirichlet_harmonic": 7,
    "maxwell_3d_plane_wave_periodic": 21,
    "navier_stokes_2d_taylor_green": 11,
    "poisson_2d_dirichlet_sin_sin": 6,
    "reaction_diffusion_2d_linear_dirichlet": 5,
    "schrodinger_1d_free_periodic_mode": 25,
    "shallow_water_1d_linearized": 17,
    "vorticity_2d_diffusion_mode": 20,
    "wave_1d_dirichlet_sine": 2,
    "burgers_inviscid_1d_periodic_implicit": 15,
    "burgers_1d_viscous_periodic": 14,
    "cahn_hilliard_1d_periodic": 34,
    "fokker_planck_2d_ou_gaussian": 28,
    "gray_scott_2d_periodic": 38,
    "laplace_2d_lshape_reentrant_singularity": 7,
    "poisson_2d_unit_disk_smooth_manufactured": 6,
    "convection_diffusion_1d_boundary_layer_eps1e3": 4,
    "euler_1d_sod_shock_tube": 13,
    "euler_1d_shu_osher": 13,
    "euler_2d_double_mach_reflection": 13,
    "porous_medium_1d_barenblatt_m2": 51,
    "kuramoto_sivashinsky_1d_longtime": 36,
    "poisson_2d_slit_domain_crack_tip": 6,
    "biharmonic_2d_lshape_clamped_manufactured": 9,
    "helmholtz_2d_annulus_high_frequency": 8,
    "advection_2d_zalesak_disk_rotation": 3,
    "advection_2d_vortex_reversal": 3,
    "burgers_1d_riemann_step_shock": 15,
    "euler_1d_leblanc_extreme_shock_tube": 13,
    "buckley_leverett_1d_sharp_front": 112,
    "conservation_law_1d_nonconvex_flux": 94,
    "eikonal_2d_point_source_obstacle": 66,
    "mhd_1d_brio_wu_shock_tube": 19,
    "mhd_2d_orszag_tang_vortex": 19,
    "allen_cahn_2d_small_epsilon_metastable": 33,
    "cahn_hilliard_2d_spinodal_decomposition": 34,
    "gray_scott_2d_spot_splitting": 38,
    "stefan_1d_one_phase_similarity": 145,
    "fisher_kpp_1d_stiff_front": 37,
}

# These additional unpublished entries overlap strongly with the fixed
# evaluation specifications. Removing them preserves broader, nonredundant
# equation-family coverage in the 151 retained entries.
REDUNDANT_LEGACY_IDS = {
    16,
    29,
    41,
    52,
    53,
    60,
    71,
    72,
    74,
    77,
    78,
    84,
    86,
    92,
    93,
    97,
    105,
    140,
    150,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _slug(value: str) -> str:
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_value.lower()).strip("_")
    return slug or "problem"


def _title(problem: dict[str, Any]) -> str:
    description = str(problem.get("description") or "").strip()
    first_line = description.splitlines()[0]
    first_sentence = first_line.split(".", 1)[0]
    if first_sentence.lower().startswith("solve "):
        first_sentence = first_sentence[6:]
    return first_sentence.strip() or str(problem["id"])


def _has_analytic(problem: dict[str, Any]) -> bool:
    analytic = problem.get("analytic_solution")
    if analytic:
        return True
    description = str(problem.get("description") or "").lower()
    if "no analytic solution" in description or "analytic solution: none" in description:
        return False
    return any(
        marker in description
        for marker in ("exact solution", "analytic solution:", "implicit solution", "similarity solution")
    )


def _load_evaluation_subsets() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sys.path.insert(0, str(PIPELINE_DIR))
    try:
        from problem_lists_0125 import _get_library

        original24 = _get_library("original24")
        hard25 = _get_library("hard")
    finally:
        sys.path.pop(0)
    return original24, hard25


def _evaluation_entry(
    problem: dict[str, Any],
    *,
    subset: str,
    release_index: int,
) -> dict[str, Any]:
    problem_id = str(problem["id"])
    if problem_id not in PARENT_LEGACY_ID:
        raise ValueError(f"Missing legacy-parent mapping for {problem_id}")
    dimension = problem.get("dimension")
    return {
        "id": problem_id,
        "release_index": release_index,
        "title": _title(problem),
        "family": problem.get("family"),
        "dimension": dimension,
        "dimensions": f"{dimension}D" if dimension is not None else None,
        "order": problem.get("order"),
        "time_dependent": problem.get("time_dependent"),
        "steady": (
            not bool(problem.get("time_dependent"))
            if problem.get("time_dependent") is not None
            else None
        ),
        "linear": problem.get("linear"),
        "stiff": problem.get("stiff"),
        "has_analytic": _has_analytic(problem),
        "description": str(problem["description"]).strip(),
        "evaluation_subset": subset,
        "evaluated": True,
        "legacy_parent_id": str(PARENT_LEGACY_ID[problem_id]),
        "source": {
            "type": "frozen_autonumerics_evaluation_specification",
            "catalog": subset,
        },
    }


def _retained_entry(problem: dict[str, Any], *, release_index: int) -> dict[str, Any]:
    legacy_id = int(problem["id"])
    row = dict(problem)
    row["id"] = f"benchmark200_{legacy_id:03d}_{_slug(str(problem.get('title') or 'problem'))}"
    row["release_index"] = release_index
    row["legacy_benchmark_id"] = str(legacy_id)
    row["evaluation_subset"] = None
    row["evaluated"] = False
    return row


def build() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = json.loads(SOURCE_PATH.read_text(encoding="utf-8"))
    if not isinstance(source, list) or len(source) != 200:
        raise ValueError("Pre-release benchmark must contain exactly 200 entries")
    source_ids = [int(item["id"]) for item in source]
    if len(set(source_ids)) != 200:
        raise ValueError("Pre-release benchmark IDs must be unique")

    original24, hard25 = _load_evaluation_subsets()
    if len(original24) != 24 or len(hard25) != 25:
        raise ValueError("Expected frozen Original-24 and Hard-25 catalogs")

    parent_ids = set(PARENT_LEGACY_ID.values())
    if parent_ids.intersection(REDUNDANT_LEGACY_IDS):
        raise ValueError("Direct parent and redundant replacement sets must be disjoint")
    replaced_ids = parent_ids | REDUNDANT_LEGACY_IDS
    if len(replaced_ids) != 49:
        raise ValueError(f"Expected 49 replaced legacy entries, found {len(replaced_ids)}")

    retained = [item for item in source if int(item["id"]) not in replaced_ids]
    if len(retained) != 151:
        raise ValueError(f"Expected 151 retained legacy entries, found {len(retained)}")

    release: list[dict[str, Any]] = []
    for problem in original24:
        release.append(
            _evaluation_entry(problem, subset="original24", release_index=len(release) + 1)
        )
    for problem in hard25:
        release.append(
            _evaluation_entry(problem, subset="hard25", release_index=len(release) + 1)
        )
    for problem in retained:
        release.append(_retained_entry(problem, release_index=len(release) + 1))

    release_ids = [item["id"] for item in release]
    if len(release) != 200 or len(set(release_ids)) != 200:
        raise ValueError("Release benchmark must contain exactly 200 unique IDs")

    manifest = {
        "benchmark_name": "AutoNumerics Benchmark-200",
        "benchmark_version": BENCHMARK_VERSION,
        "frozen_date": FROZEN_DATE,
        "problem_count": 200,
        "original24_count": 24,
        "hard25_count": 25,
        "unevaluated_general_count": 151,
        "selection_policy": (
            "The exact frozen Original-24 and Hard-25 specifications replace their "
            "closest unpublished canonical templates and 19 highly overlapping "
            "entries. No experiment accuracy, runtime, ranking, or pass/fail result "
            "is read by this build."
        ),
        "replaced_pre_release_ids": sorted(str(item) for item in replaced_ids),
        "direct_parent_pre_release_ids": sorted(str(item) for item in parent_ids),
        "redundant_pre_release_ids": sorted(str(item) for item in REDUNDANT_LEGACY_IDS),
        "source_file": SOURCE_PATH.relative_to(ROOT).as_posix(),
        "output_file": OUTPUT_PATH.relative_to(ROOT).as_posix(),
    }
    return release, manifest


def main() -> None:
    release, manifest = build()
    OUTPUT_PATH.write_text(
        json.dumps(release, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    PYTHON_ENTRYPOINT_PATH.write_text(
        '"""Portable Python entrypoint for AutoNumerics Benchmark-200 v1.0.0."""\n'
        "from __future__ import annotations\n\n"
        "import json\n"
        "from pathlib import Path\n\n"
        "_PATH = Path(__file__).with_name(\"benchmark_200_v1.json\")\n"
        "PDE_BENCHMARKS = json.loads(_PATH.read_text(encoding=\"utf-8\"))\n",
        encoding="utf-8",
    )
    manifest["source_sha256"] = _sha256(SOURCE_PATH)
    manifest["output_sha256"] = _sha256(OUTPUT_PATH)
    manifest["python_entrypoint_sha256"] = _sha256(PYTHON_ENTRYPOINT_PATH)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(release)} problems to {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
