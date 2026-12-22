"""Benchmark suites and their expansion into CPBench evaluations."""

from .aggregate import aggregate, flatten, write_csv, write_json
from .grid import Run, expand, resolve
from .manifest import (
    ManifestMismatch,
    build_manifest,
    compare_manifests,
    portable_id,
    require_comparable,
    suite_hash,
    write_manifest,
)
from .runner import (
    default_evaluate,
    load_records,
    load_results,
    parse_shard,
    run_suite,
    shard_of,
    write_report,
)
from .spec import (
    ClassRef,
    DatasetEntry,
    MethodSpec,
    ModelSpec,
    SplitSpec,
    SuiteSpec,
    default_suite_path,
    load_suite,
    parse_suite,
)

__all__ = [
    "write_report",
    "shard_of",
    "run_suite",
    "parse_shard",
    "load_results",
    "load_records",
    "default_evaluate",
    "write_manifest",
    "write_json",
    "write_csv",
    "suite_hash",
    "require_comparable",
    "portable_id",
    "flatten",
    "compare_manifests",
    "build_manifest",
    "aggregate",
    "ManifestMismatch",
    "ClassRef",
    "DatasetEntry",
    "MethodSpec",
    "ModelSpec",
    "Run",
    "SplitSpec",
    "SuiteSpec",
    "default_suite_path",
    "expand",
    "load_suite",
    "parse_suite",
    "resolve",
]
