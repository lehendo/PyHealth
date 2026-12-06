"""Benchmark suites and their expansion into CPBench evaluations."""

from .grid import Run, expand, resolve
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
