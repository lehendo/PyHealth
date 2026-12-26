"""Declarative benchmark suites: what to run, loaded from reviewable YAML.

A suite names the datasets (from the registry) and, for each, the task and the
models; the CP methods; and the shared protocol: seeds, target miscoverage levels,
split, batch size, device and metrics. :func:`pyhealth.benchmarks.cpbench.protocol.
grid.expand` turns it into one Evaluation per dataset x model x method x alpha x
seed. Classes are referenced by dotted import path, so adding a method, model or
task to PyHealth needs no change here beyond naming it.

Examples:
    >>> suite = load_suite()
    >>> suite.name
    'smoke'
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from ..registry.datasets import PROFILES, _UniqueKeyLoader

_SUITE_KEYS = {
    "name", "description", "seeds", "alphas", "split", "batch_size", "device",
    "metrics", "methods", "datasets", "redraws",
}
_SUITE_REQUIRED = {"name", "seeds", "alphas", "metrics", "methods", "datasets"}


@dataclass(frozen=True)
class ClassRef:
    """A class named by dotted import path, with constructor parameters.

    Examples:
        >>> ClassRef("pyhealth.models.MLP", {"hidden_dim": 8}).path
        'pyhealth.models.MLP'
    """

    path: str
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelSpec:
    """Modelspec.

    Examples:
        >>> ModelSpec("mlp", "pyhealth.models.MLP").name
        'mlp'
    """
    name: str
    cls: str
    params: Mapping[str, Any] = field(default_factory=dict)
    training: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MethodSpec:
    """Methodspec.

    Examples:
        >>> MethodSpec("label", "pyhealth.calib.predictionset.LABEL").name
        'label'
    """
    name: str
    cls: str
    params: Mapping[str, Any] = field(default_factory=dict)
    options: Mapping[str, Any] = field(default_factory=dict)
    tune: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DatasetEntry:
    """Datasetentry.

    Examples:
        >>> entry = DatasetEntry("mimic3", task, models)  # doctest: +SKIP
    """
    name: str
    task: ClassRef
    models: tuple[ModelSpec, ...]
    profile: str = "full"
    methods: tuple[str, ...] | None = None
    attributes: Mapping[str, str] = field(default_factory=dict)
    subgroups: tuple[str, ...] = ()


@dataclass(frozen=True)
class SplitSpec:
    """Splitspec.

    Examples:
        >>> SplitSpec().ratios
        (0.6, 0.2, 0.2)
    """
    cls: str = "pyhealth.datasets.PatientSplit"
    ratios: tuple[float, ...] = (0.6, 0.2, 0.2)
    params: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RedrawSpec:
    """Calibration/test re-draws per seed: how many, the calibration share, budgets.

    Examples:
        >>> RedrawSpec(10).calibration_fraction
        0.5
    """

    count: int
    calibration_fraction: float = 0.5
    calibration_patients: tuple[int, ...] = ()
    calibrate_on: tuple[str, ...] = ()
    test_shift: tuple[tuple[str, float, str], ...] = ()  # (kind, strength, calibration)


@dataclass(frozen=True)
class SuiteSpec:
    """Suitespec.

    Examples:
        >>> suite = load_suite()  # doctest: +SKIP
    """
    name: str
    seeds: tuple[int, ...]
    alphas: tuple[float, ...]
    metrics: tuple[str, ...]
    methods: tuple[MethodSpec, ...]
    datasets: tuple[DatasetEntry, ...]
    split: SplitSpec = SplitSpec()
    batch_size: int = 32
    device: str = "cpu"
    description: str = ""
    redraws: RedrawSpec | None = None


def default_suite_path(name: str = "smoke") -> Path:
    """Path of a suite packaged under ``configs/suites``.

    Examples:
        >>> default_suite_path().name
        'smoke.yaml'
    """
    root = Path(str(resources.files("pyhealth.benchmarks.cpbench").joinpath("configs")))
    return root / "suites" / f"{name}.yaml"


def _only(mapping: Mapping, allowed: set, required: set, where: str) -> None:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{where}: expected a mapping, got {type(mapping).__name__}")  # noqa: TRY004 - a bad config value is a ValueError here
    missing = required - set(mapping)
    if missing:
        raise ValueError(f"{where}: missing required keys {sorted(missing)}")
    unknown = set(mapping) - allowed
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")


def _dotted(value: Any, where: str) -> str:
    if not isinstance(value, str) or "." not in value or value.startswith("."):
        raise ValueError(f"{where}: expected a dotted import path, got {value!r}")
    return value


def _unique(names, where: str) -> None:
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError(f"{where}: duplicate names in {names}")


def _model(raw: Mapping) -> ModelSpec:
    _only(raw, {"name", "class", "params", "training"}, {"name", "class"}, "model")
    return ModelSpec(
        name=str(raw["name"]),
        cls=_dotted(raw["class"], f"model {raw['name']!r}"),
        params=dict(raw.get("params") or {}),
        training=dict(raw.get("training") or {}),
    )


def _method(raw: Mapping) -> MethodSpec:
    _only(raw, {"name", "class", "params", "options", "tune"}, {"name", "class"}, "method")
    options = raw.get("options") or {}
    if not isinstance(options, Mapping):
        raise ValueError(f"method {raw['name']!r}: options must be a mapping")  # noqa: TRY004 - a bad config value is a ValueError here
    if "tune" in options:
        raise ValueError(f"method {raw['name']!r}: give tune beside options, not inside them")
    return MethodSpec(
        name=str(raw["name"]),
        cls=_dotted(raw["class"], f"method {raw['name']!r}"),
        params=dict(raw.get("params") or {}),
        options=dict(options),
        tune=_tune(raw.get("tune"), f"method {raw['name']!r}"),
    )


def _dataset(raw: Mapping) -> DatasetEntry:
    where = f"dataset {raw.get('name')!r}"
    allowed = {"name", "profile", "task", "models", "methods", "subgroups"}
    _only(raw, allowed, {"name", "task", "models"}, where)
    subgroups = raw.get("subgroups") or []
    if not isinstance(subgroups, list) or not all(isinstance(s, str) and s for s in subgroups):
        raise ValueError(f"{where}: subgroups must list sample field names")
    _unique(subgroups, f"{where} subgroups")
    profile = raw.get("profile", "full")
    if profile not in PROFILES:
        raise ValueError(f"{where}: profile must be one of {PROFILES}, got {profile!r}")
    task = raw["task"]
    _only(task, {"class", "params", "attributes"}, {"class"}, f"{where} task")
    attributes = task.get("attributes") or {}
    if not isinstance(attributes, Mapping):
        raise ValueError(f"{where} task: attributes must map sample fields to table.column")  # noqa: TRY004 - a bad config value is a ValueError here
    models = tuple(_model(m) for m in raw["models"])
    if not models:
        raise ValueError(f"{where}: needs at least one model")
    _unique((m.name for m in models), f"{where} models")
    methods = raw.get("methods")
    return DatasetEntry(
        name=str(raw["name"]),
        task=ClassRef(_dotted(task["class"], f"{where} task"), dict(task.get("params") or {})),
        models=models,
        profile=profile,
        methods=None if methods is None else tuple(str(m) for m in methods),
        attributes=dict(attributes),
        subgroups=tuple(subgroups),
    )


def parse_suite(document: Mapping) -> SuiteSpec:
    """Validate a parsed suite document and build the spec.

    Raises:
        ValueError: On unknown or missing keys, bad seeds, alphas, ratios, names,
            profiles or import paths, or a dataset naming an undeclared method.

    Examples:
        >>> suite = parse_suite(yaml.safe_load(text))  # doctest: +SKIP
    """
    _only(document, _SUITE_KEYS, _SUITE_REQUIRED, "suite")
    seeds = tuple(document["seeds"])
    if not seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds):
        raise ValueError(f"suite: seeds must be a non-empty list of integers, got {seeds!r}")
    _unique(seeds, "suite seeds")
    alphas = tuple(float(a) for a in document["alphas"])
    if not alphas or not all(0.0 < a < 1.0 for a in alphas):
        raise ValueError(f"suite: alphas must be a non-empty list in (0, 1), got {alphas!r}")
    _unique(alphas, "suite alphas")
    metrics = tuple(str(m) for m in document["metrics"])
    if not metrics:
        raise ValueError("suite: metrics must not be empty")
    methods = tuple(_method(m) for m in document["methods"])
    if not methods:
        raise ValueError("suite: needs at least one method")
    _unique((m.name for m in methods), "suite methods")
    datasets = tuple(_dataset(d) for d in document["datasets"])
    if not datasets:
        raise ValueError("suite: needs at least one dataset")
    # one dataset may appear with several tasks; this is the identity of a result cell
    _unique(
        (f"{d.name}/{d.profile}/{d.task.path.rsplit('.', 1)[-1]}" for d in datasets),
        "suite datasets",
    )
    declared = {m.name for m in methods}
    for entry in datasets:
        unknown = set(entry.methods or ()) - declared
        if unknown:
            raise ValueError(f"dataset {entry.name!r}: methods {sorted(unknown)} are not declared")

    split_raw = document.get("split") or {}
    _only(split_raw, {"class", "ratios", "params"}, set(), "suite split")
    split_params = split_raw.get("params")
    if split_params is not None and "ratios" in split_raw:
        raise ValueError("suite split: give ratios or params, not both")
    if split_params is not None and not isinstance(split_params, Mapping):
        raise ValueError("suite split: params must be a mapping")
    ratios = tuple(float(r) for r in split_raw.get("ratios", SplitSpec().ratios))
    redraws = _redraws(document.get("redraws"))
    # With re-draws the last part is the held-out pool that calibration and test share;
    # with calibrate_on a source calibration part precedes it.
    lengths = (3, 4) if redraws is None or redraws.calibrate_on else (2, 3)
    if redraws is not None and split_params is None and "ratios" not in split_raw:
        raise ValueError(
            "suite split: with redraws give ratios as (train, pool) or (train, validation, pool)"
        )
    if split_params is None and (
        len(ratios) not in lengths or any(r <= 0 for r in ratios) or abs(sum(ratios) - 1) > 1e-9
    ):
        raise ValueError(
            f"suite split: ratios must be {lengths[0]} or {lengths[1]} positive values "
            f"summing to 1, got {ratios}"
        )
    split = SplitSpec(
        _dotted(split_raw.get("class", SplitSpec().cls), "suite split"),
        ratios,
        dict(split_params or {}),
    )

    batch_size = document.get("batch_size", 32)
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(f"suite: batch_size must be a positive integer, got {batch_size!r}")
    return SuiteSpec(
        name=str(document["name"]),
        seeds=seeds,
        alphas=alphas,
        metrics=metrics,
        methods=methods,
        datasets=datasets,
        split=split,
        batch_size=batch_size,
        device=str(document.get("device", "cpu")),
        description=str(document.get("description", "")),
        redraws=redraws,
    )


def _tune(raw, where) -> Mapping[str, Any]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError(f"{where}: tune must map parameter names to lists of values")
    for name, values in raw.items():
        if not isinstance(values, list) or not values:
            raise ValueError(f"{where}: tune[{name!r}] must be a nonempty list, got {values!r}")
    return {str(name): list(values) for name, values in raw.items()}


def _redraws(raw) -> RedrawSpec | None:
    if raw is None:
        return None
    allowed = {"count", "calibration_fraction", "calibration_patients", "calibrate_on", "test_shift"}
    _only(raw, allowed, {"count"}, "suite redraws")
    count = raw["count"]
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 10_000:
        raise ValueError(f"suite redraws: count must be an integer in [1, 10000], got {count!r}")
    fraction = float(raw.get("calibration_fraction", 0.5))
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"suite redraws: calibration_fraction must be in (0, 1), got {fraction}")
    budgets = raw.get("calibration_patients", [])
    if not isinstance(budgets, (list, tuple)) or not all(
        isinstance(b, int) and not isinstance(b, bool) and b >= 1 for b in budgets
    ):
        raise ValueError(
            f"suite redraws: calibration_patients must be a list of positive integers, got {budgets!r}"
        )
    _unique(budgets, "suite redraws calibration_patients")
    sources = raw.get("calibrate_on", [])
    if (
        not isinstance(sources, (list, tuple))
        or ("calibrate_on" in raw and not sources)
        or not set(map(str, sources)) <= {"source", "pool"}
    ):
        raise ValueError(
            f"suite redraws: calibrate_on must list 'source' and/or 'pool', got {sources!r}"
        )
    _unique(sources, "suite redraws calibrate_on")
    shifts = []
    for item in raw.get("test_shift", []):
        if (
            not isinstance(item, Mapping)
            or set(item) - {"kind", "strength", "calibration"}
            or item.get("kind") not in ("label", "covariate", "confidence")
            or isinstance(item.get("strength"), bool)
            or not isinstance(item.get("strength"), (int, float))
            or item.get("calibration", "source") not in ("source", "target")
        ):
            raise ValueError(
                "suite redraws: test_shift lists mappings with kind ('label', 'covariate' or 'confidence'), "
                f"a numeric strength and optionally calibration ('source' or 'target'), got {item!r}"
            )
        shifts.append((item["kind"], float(item["strength"]), item.get("calibration", "source")))
    _unique(shifts, "suite redraws test_shift")
    return RedrawSpec(count, fraction, tuple(budgets), tuple(sources), tuple(shifts))


def load_suite(path: os.PathLike | None = None) -> SuiteSpec:
    """Read a suite from YAML (default: the packaged smoke suite).

    Raises:
        ValueError: If the file is malformed or fails validation, including
            duplicate keys.

    Examples:
        >>> suite = load_suite()  # doctest: +SKIP
    """
    path = Path(path) if path is not None else default_suite_path()
    with open(path, "r", encoding="utf-8") as handle:
        document = yaml.load(handle, Loader=_UniqueKeyLoader)
    return parse_suite(document)
