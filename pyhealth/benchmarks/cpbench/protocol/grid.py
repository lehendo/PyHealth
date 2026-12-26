"""Expand a suite into the Evaluations CPBench runs.

One Evaluation per dataset x model x method x alpha x seed. A seed controls the
data split, the base model's training and the method's calibration randomness, so
every seed is an independent repetition of the whole pipeline. Method wiring is
generic: a method receives ``alpha`` and ``random_state`` only if its constructor
accepts them, so adding a method to PyHealth needs no change here.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Any

from pyhealth.benchmarks import Evaluation

from ..registry.datasets import dataset_block
from .spec import DatasetEntry, MethodSpec, SuiteSpec


@dataclass(frozen=True)
class Run:
    """One Evaluation and where it sits in the grid.

    Attributes:
        evaluation: The Evaluation CPBench runs.
        cell: What the repetitions of this run have in common: dataset, profile,
            task, model, method and alpha. Runs that differ only in seed share a cell.
        seed: The repetition's seed.
        redraw: The calibration/test re-draw within the seed, or None without re-draws.

    Examples:
        >>> run = Run(evaluation, {"dataset": "mimic3", "alpha": 0.1}, seed=42)  # doctest: +SKIP
    """

    evaluation: Evaluation
    cell: Mapping[str, Any]
    seed: int
    redraw: int | None = None

    @property
    def cell_key(self) -> tuple[tuple[str, Any], ...]:
        """Hashable, order-independent identity of the cell."""
        return tuple(sorted(self.cell.items()))


def resolve(path: str):
    """Import the object a dotted path names.

    Raises:
        ValueError: If the module or the attribute does not exist.

    Examples:
        >>> resolve("collections.OrderedDict").__name__
        'OrderedDict'
    """
    module_name, _, attribute = path.rpartition(".")
    try:
        return getattr(import_module(module_name), attribute)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"cannot import {path!r}: {error}") from error


def accepted_parameters(cls) -> frozenset:
    """Explicitly named constructor parameters of a class and its parents.

    Parameters swallowed by ``**kwargs`` are not counted, so a typo in a suite is
    caught here instead of surfacing deep inside a run (or never).

    Examples:
        >>> class Method:
        ...     def __init__(self, model, alpha=0.1): pass
        >>> "alpha" in accepted_parameters(Method)
        True
    """
    names = set()
    for klass in cls.__mro__:
        init = klass.__dict__.get("__init__")
        if init is None or klass is object:
            continue
        for name, parameter in inspect.signature(init).parameters.items():
            if parameter.kind not in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                names.add(name)
    return frozenset(names) - {"self"}


def method_parameters(method: MethodSpec, method_class, alpha, seed) -> dict[str, Any]:
    """Constructor parameters for one method in one cell and repetition.

    ``alpha`` and ``random_state`` are set only when the constructor accepts them and
    the suite did not fix them explicitly.

    Examples:
        >>> params = method_parameters(method, method_class, alpha=0.1, seed=42)  # doctest: +SKIP
    """
    accepted = accepted_parameters(method_class)
    params = dict(method.params)
    if alpha is not None:
        params["alpha"] = alpha
    if "random_state" in accepted and "random_state" not in method.params:
        params["random_state"] = seed
    unknown = set(method.params) - accepted
    if unknown:
        raise ValueError(
            f"method {method.name!r}: {method_class.__name__} does not take {sorted(unknown)}"
        )
    return params


def _method_options(method: MethodSpec, method_class) -> dict[str, Any]:
    """Adapter options, with the tuning grid checked against the constructor."""
    options = {"calibration_kwargs": {}, **dict(method.options)}
    if method.tune:
        unknown = set(method.tune) - accepted_parameters(method_class)
        fixed = set(method.tune) & (set(method.params) | {"alpha", "random_state"})
        if unknown or fixed:
            raise ValueError(
                f"method {method.name!r}: cannot tune "
                f"{sorted(unknown | fixed)} (not a {method_class.__name__} parameter, "
                "already fixed in params, or set by the suite)"
            )
        options["tune"] = {name: list(values) for name, values in method.tune.items()}
    return options


def _methods_for(entry: DatasetEntry, suite: SuiteSpec) -> Sequence[MethodSpec]:
    if entry.methods is None:
        return suite.methods
    wanted = set(entry.methods)
    return tuple(m for m in suite.methods if m.name in wanted)


def expand(
    suite: SuiteSpec,
    *,
    roots: Mapping[str, os.PathLike] | None = None,
    cache_root: os.PathLike | None = None,
    dataset_blocks: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[Run]:
    """Build every Run of a suite.

    Args:
        suite: The validated suite.
        roots: Dataset root overrides, as for the registry.
        cache_root: Cache root, as for the registry.
        dataset_blocks: Ready-made ``{"class", "params"}`` dataset blocks by
            ``"<name>"``, used instead of the registry (for custom datasets and tests).

    Returns:
        The runs, ordered dataset, model, method, alpha, seed.

    Raises:
        ValueError: If a class path does not import, a method does not accept its
            parameters, or two runs would be identical.

    Examples:
        >>> runs = expand(load_suite(), roots={"mimic3": "/data/mimic3"})  # doctest: +SKIP
    """
    split_class = resolve(suite.split.cls)
    runs: list[Run] = []
    for entry in suite.datasets:
        block = (dataset_blocks or {}).get(entry.name) or dataset_block(
            entry.name, profile=entry.profile, roots=roots, cache_root=cache_root
        )
        task = {"class": resolve(entry.task.path), "params": dict(entry.task.params)}
        if entry.attributes:  # absent otherwise, so other evaluations keep their ids
            task["attributes"] = dict(entry.attributes)
        for model in entry.models:
            model_block = {
                "class": resolve(model.cls),
                "params": dict(model.params),
                "training": dict(model.training),
            }
            for method in _methods_for(entry, suite):
                method_class = resolve(method.cls)
                takes_alpha = "alpha" in accepted_parameters(method_class)
                budgets = (suite.redraws and suite.redraws.calibration_patients) or (None,)
                sources = (suite.redraws and suite.redraws.calibrate_on) or (None,)
                shifts = (suite.redraws and suite.redraws.test_shift) or (None,)
                for alpha, budget, source, shift in (
                    (a, b, c, t)
                    for a in (suite.alphas if takes_alpha else (None,))
                    for b in budgets
                    for c in sources
                    for t in shifts
                ):
                    cell = {
                        "dataset": entry.name,
                        "profile": entry.profile,
                        "task": entry.task.path.rsplit(".", 1)[-1],
                        "model": model.name,
                        "method": method.name,
                        "alpha": alpha,
                    }
                    if budget is not None:
                        cell["calibration_patients"] = budget
                    if source is not None:
                        cell["calibrate_on"] = source
                    if shift is not None:
                        cell["test_shift"] = f"{shift[0]}{shift[1]:+g}/{shift[2]}"
                    draws = (
                        (None,) if suite.redraws is None else range(suite.redraws.count)
                    )
                    for seed, draw in ((s, d) for s in suite.seeds for d in draws):
                        # Method randomness differs between re-draws; training does not.
                        method_seed = seed if draw is None else seed * 10_000 + draw
                        redraw_block = (
                            {}
                            if draw is None
                            else {
                                "redraw": {
                                    "index": draw,
                                    "calibration_fraction": suite.redraws.calibration_fraction,
                                    **({} if budget is None else {"calibration_patients": budget}),
                                    **({} if source is None else {"calibrate_on": source}),
                                    **(
                                        {}
                                        if shift is None
                                        else {"test_shift": {"kind": shift[0], "strength": shift[1], "calibration": shift[2]}}
                                    ),
                                }
                            }
                        )
                        evaluation = Evaluation(
                            {
                                "dataset": dict(block),
                                "task": task,
                                "model": model_block,
                                "method": {
                                    "class": method_class,
                                    "params": method_parameters(method, method_class, alpha, method_seed),
                                    "options": _method_options(method, method_class),
                                },
                                "metrics": list(suite.metrics),
                                "protocol": {
                                    "split": {
                                        "class": split_class,
                                        "params": (
                                            {**dict(suite.split.params), "seed": seed}
                                            if suite.split.params
                                            else {"ratios": list(suite.split.ratios), "seed": seed}
                                        ),
                                    },
                                    "seed": seed,
                                    **redraw_block,
                                    **(
                                        {"subgroups": list(entry.subgroups)}
                                        if entry.subgroups
                                        else {}
                                    ),
                                    "batch_size": suite.batch_size,
                                    "device": suite.device,
                                    "order": "dataset",
                                    "feedback": "immediate"
                                    if getattr(method_class, "requires_feedback", False)
                                    else "none",
                                },
                            }
                        )
                        runs.append(Run(evaluation, dict(cell), seed, draw))
    ids = [run.evaluation.id for run in runs]
    if len(set(ids)) != len(ids):
        raise ValueError("the suite expands to duplicate evaluations")
    return runs
