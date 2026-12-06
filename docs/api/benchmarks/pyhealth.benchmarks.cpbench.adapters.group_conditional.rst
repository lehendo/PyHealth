.. _cpbench-group-conditional:

pyhealth.benchmarks.cpbench.adapters.group_conditional
======================================================

``GroupConditionalConformal`` calibrates one threshold per subgroup, so coverage
holds within each group instead of only on average. The group of every sample is
read from the sample field named by the method's ``group_key`` parameter
(default ``"subgroup"``). The field must exist on every sample of the task's
dataset but does not need to be a model feature. A missing field fails the
evaluation with the name of the field.

The adapter requests the group of each calibration and test sample as a batch
field, so cached runs, which never reload the dataset, serve it from the saved
base outputs. With ``cache_dir`` set, the saved prediction file also holds the
group of every test row under ``batch:<group_key>``, ready for per-group
analysis.

The result's metadata reports ``group_key``, ``group_thresholds`` (the
calibrated threshold of every group), ``marginal_threshold`` (the fallback), and
``unseen_group_rows``: how many test rows belonged to a group absent from the
calibration set and so used the marginal threshold. A nonzero count means the
group-conditional guarantee did not apply to those rows.

The method supports multiclass models; a binary model fails the evaluation.

.. code-block:: python

    from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
    from pyhealth.benchmarks import Evaluation
    from pyhealth.benchmarks.cpbench import CPBench
    from pyhealth.calib.predictionset import GroupConditionalConformal
    from pyhealth.datasets import PatientSplit
    from pyhealth.models import MLP

    evaluation = Evaluation({
        # groups=3 adds a text "group" field to every sample.
        "dataset": {
            "class": SyntheticDataset,
            "params": {"seed": 5, "mode": "multiclass", "groups": 3},
        },
        "task": {"class": SyntheticTask, "params": {"mode": "multiclass"}},
        "model": {
            "class": MLP,
            "params": {"embedding_dim": 8, "hidden_dim": 8},
            "training": {"epochs": 1},
        },
        "method": {
            "class": GroupConditionalConformal,
            "params": {"alpha": 0.1, "group_key": "group", "random_state": 17},
            "options": {"calibration_kwargs": {}},
        },
        "metrics": ["accuracy", "miscoverage_overall_ps", "set_size"],
        "protocol": {
            "split": {
                "class": PatientSplit,
                "params": {"ratios": [0.4, 0.4, 0.2], "seed": 5},
            },
            "seed": 17,
            "batch_size": 16,
            "device": "cpu",
            "order": "dataset",
            "feedback": "none",
        },
    })

    result = CPBench().evaluate([evaluation])[evaluation]
    assert result.status == "success", result.metadata
    print(result.metadata["group_thresholds"])

Shared evaluation and cache settings are documented in
:doc:`pyhealth.benchmarks.cpbench`.

API Reference
-------------

.. autofunction:: pyhealth.benchmarks.cpbench.adapters.group_conditional.run
