.. _cpbench-protocol:

pyhealth.benchmarks.cpbench.protocol
====================================

A *suite* is a reviewable YAML file that says what a CPBench run covers: which
registered datasets, with which task and models, which CP methods, and the shared
protocol (seeds, target miscoverage levels, split, batch size, device and metrics).
:func:`~pyhealth.benchmarks.cpbench.protocol.expand` turns it into one
:class:`~pyhealth.benchmarks.Evaluation` per dataset, model, method, alpha and seed.

.. code-block:: yaml

    name: example
    seeds: [42, 43, 44, 45, 46]
    alphas: [0.01, 0.05, 0.1, 0.2]
    split:
      class: pyhealth.datasets.PatientSplit
      ratios: [0.6, 0.2, 0.2]
    batch_size: 64
    device: cuda
    metrics: [accuracy, miscoverage_overall_ps, set_size]
    methods:
      - {name: naive, class: pyhealth.calib.predictionset.BaseConformal}
      - {name: label, class: pyhealth.calib.predictionset.LABEL}
    datasets:
      - name: mimic4            # a name from the dataset registry
        profile: full           # "smoke" loads the dev subset
        task: {class: pyhealth.tasks.MortalityPredictionMIMIC4}
        models:
          - name: rnn
            class: pyhealth.models.RNN
            params: {embedding_dim: 128, hidden_dim: 128}
            training: {epochs: 20}

What a seed controls
--------------------

A seed controls the data split, the base model's training, and the method's own
calibration randomness. Every seed is therefore an independent repetition of the
whole pipeline, and mean and standard deviation across seeds reflect all three.

Generic method wiring
---------------------

Classes are named by dotted import path. A method receives ``alpha`` only if its
constructor accepts it, and ``random_state`` only if it accepts that and the suite
did not fix it, so a method added to PyHealth runs on every compatible dataset
without any change here. A method with no ``alpha`` runs once per seed. Parameters
a method does not accept raise instead of being ignored.

Cells and runs
--------------

Each :class:`~pyhealth.benchmarks.cpbench.protocol.Run` carries its Evaluation, its
``cell`` (dataset, profile, task, model, method and alpha) and its seed. Runs that
differ only in seed share a cell, which is the unit that results are aggregated over.

Validation
----------

Unknown keys, duplicate keys, empty or duplicate seeds, alphas outside (0, 1),
ratios that do not sum to one, unknown profiles, malformed import paths and a
dataset that names an undeclared method all raise when the suite loads.

API Reference
-------------

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.load_suite

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.parse_suite

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.expand

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.resolve

.. autoclass:: pyhealth.benchmarks.cpbench.protocol.SuiteSpec
    :members:
    :undoc-members:

.. autoclass:: pyhealth.benchmarks.cpbench.protocol.Run
    :members:
    :undoc-members:
