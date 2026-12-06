"""Choose a method's hyperparameters on the tune part, then run it as usual.

Each candidate is evaluated by the method's own adapter on two patient-disjoint halves
of the validation (tune) part: it is calibrated on one half and scored on the other. The
candidate with the smallest mean prediction set size wins, the criterion Angelopoulos et
al. (2021, "Uncertainty Sets for Image Classifiers using Conformal Prediction") use for
the RAPS parameters. The calibration and test parts are never seen while choosing.
"""

from copy import deepcopy
from dataclasses import replace
from itertools import product

from pyhealth.benchmarks import Evaluation

TUNING_METRIC = "set_size"


def candidates(grid):
    """Every combination of a parameter grid, in the grid's order.

    Examples:
        >>> candidates({"a": [1, 2], "b": [3]})
        [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]
    """
    names = list(grid)
    return [dict(zip(names, values)) for values in product(*(grid[n] for n in names))]


def run_tuned(evaluation, cache_dir, run):
    """Run ``evaluation`` with ``run``, first tuning it if its method asks for it.

    ``method.options["tune"]`` maps parameter names to candidate values. ``run`` is
    called as ``run(evaluation, cache_dir)``. The chosen values are returned in the
    result's metadata under ``tuned_params``. A candidate that fails raises, so a
    choice is never made among only the candidates that happened to work.
    """
    grid = evaluation.params["method"].get("options", {}).get("tune")
    if not grid:
        return run(evaluation, cache_dir)

    base = deepcopy(dict(evaluation.params))
    del base["method"]["options"]["tune"]

    def with_params(chosen, **protocol):
        params = deepcopy(base)
        params["method"].setdefault("params", {}).update(chosen)
        params["protocol"].update(protocol)
        return params

    scores = []
    for candidate in candidates(grid):
        params = with_params(candidate, tuning=True)
        params["metrics"] = [TUNING_METRIC]
        result = run(Evaluation(params), cache_dir)
        if result.status != "success":
            raise ValueError(
                f"tuning candidate {candidate} failed: {result.metadata.get('error')}"
            )
        scores.append((float(result.metrics[TUNING_METRIC]), candidate))

    _, best = min(scores, key=lambda item: item[0])  # ties: the first in grid order
    result = run(Evaluation(with_params(best)), cache_dir)

    return replace(result, metadata={**result.metadata, "tuned_params": best})
