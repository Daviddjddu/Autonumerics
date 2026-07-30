# AutoNumerics Benchmark-200

`benchmark_200_v1.json` is the authoritative Benchmark-200 v1.0.0 catalog.
It contains exactly 200 unique top-level problems:

- 24 frozen Original-24 main-evaluation problems;
- 25 frozen Hard-25 stress-test problems;
- 151 additional, unevaluated problems retained from the unpublished
  pre-release catalog.

The 49 evaluated entries use the same problem IDs and natural-language
descriptions as the experiment runners. They were not reconstructed from
result files.

## Files

- `benchmark_200_v1.json`: authoritative, portable release catalog.
- `Benchmark-200.py`: Python entrypoint exposing `PDE_BENCHMARKS`.
- `benchmark_200_v1_manifest.json`: version, counts, replacement policy, and
  content hashes.
- `build_release_benchmark.py`: deterministic release builder.
- `provenance/`: unpublished source catalog, source trace, and mathematical
  audit used to construct the release.

The build script reads no experimental accuracy, runtime, ranking, pass/fail,
or selection result:

```bash
python benchmarks/build_release_benchmark.py
```

To list all 200 release problems through the AutoNumerics runner:

```bash
./scripts/run_main.sh --which benchmark200 --list-problems
```

To run one of the evaluated entries through the Benchmark-200 catalog:

```bash
./scripts/run_main.sh \
  --which benchmark200 \
  --problem-id advection_2d_periodic_sin \
  --output-root outputs/benchmark200
```

The pre-release source catalog was not publicly frozen. Benchmark-200 v1.0.0
therefore replaces 49 pre-release entries before publication: 30 closest
canonical templates and 19 highly overlapping entries. The exact replacement
IDs and selection policy are recorded in `benchmark_200_v1_manifest.json`.
