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

Calibration and test re-draws
-----------------------------

Split conformal coverage is a guarantee over the draw of the calibration set, so one
calibration set per trained model measures it with a lot of noise. A suite can re-draw
calibration and test several times for every seed while reusing that seed's model:

.. code-block:: yaml

    seeds: [42, 43, 44, 45, 46]
    split: {ratios: [0.6, 0.1, 0.3]}   # training, validation, held-out pool
    redraws: {count: 20, calibration_fraction: 0.5}

The split then returns the training part, optionally a validation part, and a held-out
pool. Each re-draw assigns the pool's patients to calibration or test from the seed and
the re-draw number. The model is trained once per seed and the pool's model outputs are
computed once. The method's random state differs between re-draws.

``calibration_patients: [50, 100, 200]`` adds a calibration budget sweep: every budget is
its own cell, a smaller budget is a subset of a larger one, and all budgets of a re-draw
are scored on the same test patients.

``calibrate_on: [source, pool]`` compares calibrating on source data with recalibrating
on target data. The split then returns the training part, a source calibration part and
the held-out pool, which is what :class:`~pyhealth.benchmarks.cpbench.scenarios.ShiftSplit`
produces. ``source`` calibrates on the source part, ``pool`` on the calibration share of
the target pool, and both are scored on the same test share of the pool.

In reports, each metric's re-draws are averaged within a seed first, so ``mean``,
``std`` and ``n`` are over seeds. ``draw_std`` is the spread over all re-draws, which
includes calibration set variability, and ``n_draws`` counts them.

.. autofunction:: pyhealth.benchmarks.cpbench.shared.redraws.calibration_rows

Set metrics and intervals
-------------------------

Besides PyHealth's multiclass metrics, a suite can request ``empty_rate``,
``singleton_rate``, ``singleton_accuracy``, ``worst_class_coverage``,
``class_coverage_gap`` and ``size_stratified_coverage_violation``. Every summarized
metric has ``mean``, ``ci95`` (the half-width of a 95% t-interval over seeds) and
``std``.

.. autofunction:: pyhealth.benchmarks.cpbench.shared.set_metrics.set_metrics

Multilabel set predictors
-------------------------

``ConformalRiskControl`` runs on multilabel tasks. Besides PyHealth's multilabel
metrics, a suite can request ``false_negative_rate``, ``false_discovery_rate`` and
``empty_rate``. Coverage columns are added only for ``loss: miscoverage``; with the
false negative rate the target ``alpha`` bounds that rate instead.

.. autofunction:: pyhealth.benchmarks.cpbench.shared.set_metrics.multilabel_set_metrics

Segmentation
------------

``ConformalRiskControl`` runs on segmentation tasks with ``options: {segmentation: true}``,
calibrating the share of each image's true foreground that the predicted mask misses.
The metrics are ``false_negative_rate``, ``false_discovery_rate``,
``miscoverage_overall_ps``, ``empty_rate``, ``set_size`` (predicted pixels) and
``predicted_fraction``.

.. autofunction:: pyhealth.benchmarks.cpbench.adapters.segmentation.mask_metrics

Regression
----------

``SplitConformalRegressor``, ``NormalizedResidualRegressor`` and
``ConformalizedQuantileRegressor`` run on regression tasks with the metrics
``miscoverage_overall_ps``, ``interval_width``, ``median_interval_width`` and ``mae``,
all in the label's original units. ``set_size`` is the mean width, so tuning works.

Online methods
--------------

``AdaptiveConformalInference`` processes the test part as a stream: each label is
revealed after its own prediction, and suites set this feedback automatically. The
stream is in dataset order unless ``options: {order_by: ...}`` sorts it, by a sample
field or by a registry shift axis such as ``{dataset: mimic4, axis: temporal}``.

Survival
--------

``ConformalizedSurvivalDistribution`` runs on tasks whose model returns survival curves,
such as ``SurvivalMDN``. It reports lower bounds on survival time and calibrated curves:
``miscoverage_lower``, ``miscoverage_upper``, ``miscoverage_ipcw``, ``mean_lower_bound``,
``median_lower_bound``, ``concordance``, ``ibs``, ``d_calibration_statistic`` and
``d_calibration_p_value``. A ``raw_`` prefix scores the model before calibration.
Censoring hides some outcomes, so these cells get no ``meets_target`` verdict, and
tuning is not available. ``DRCOSARC`` runs the same way; its censoring model is the
same architecture trained with the event indicator flipped.

.. autofunction:: pyhealth.benchmarks.cpbench.adapters.survival.survival_metrics

Label shift
-----------

``LabelShift`` needs the test class frequencies. A suite sets
``options: {target_label_dist: bbse}`` to estimate them from unlabeled test predictions,
or ``oracle`` to take them from the test labels as a reference.

.. autofunction:: pyhealth.benchmarks.cpbench.shared.label_shift.target_label_distribution

Subgroups from patient records
------------------------------

A dataset entry's task may add record fields to every sample, and the entry may list
the fields to report as subgroups:

.. code-block:: yaml

    task:
      class: pyhealth.tasks.MortalityPredictionMIMIC4
      attributes:
        sex: patients.gender
        age_band: {from: patients.anchor_age, bins: [45, 65, 80]}
        race_ethnicity: {from: admissions.race, categories: race_ethnicity}
    subgroups: [sex, age_band, race_ethnicity]

Every method then reports, for each field and group, its miscoverage and set size or
interval width (false negative rate for multilabel sets), the worst group and the gap.
``group_conditional`` calibrates per group instead, with ``params: {group_key: sex}``.

.. autoclass:: pyhealth.benchmarks.cpbench.shared.sample_attributes.WithSampleAttributes

.. autofunction:: pyhealth.benchmarks.cpbench.shared.subgroups.group_report

Timing
------

Run records keep ``calibration_seconds`` and ``prediction_seconds`` of the method under
``timing``, and report rows give their means over successful runs. With cached model
outputs these are the times of the conformal procedure alone; a tuned method's times
include its candidates.

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.timing.method_timing

Worst-slab coverage
-------------------

Adding ``worst_slab_coverage`` to a classification suite's metrics reports the coverage
of the worst-covered slab of the model's embedding space. It needs a cache directory and a
model that returns embeddings.

.. autofunction:: pyhealth.metrics.prediction_set.worst_slab_coverage

EnbPI
-----

``EnbPI`` trains a bootstrap ensemble of the suite's model on the training split
(``options: {ensemble: {n_models: 30, block_size: 1}}``), streams the calibration split
through its online update and then the test split. Members are cached and shared by all
re-draws of a seed. It uses each test outcome after predicting it, like
``AdaptiveConformalInference``.

Generation
----------

``ConformalLanguageModeling`` runs on next-visit code generation with ``GPT2`` and the
``EHRSequenceGenerationMIMIC4`` task. A visit sample is admissible when its code overlap
with the recorded visit reaches ``options.judge.threshold``, so results depend on that
judge; report it with them.

.. autofunction:: pyhealth.benchmarks.cpbench.adapters.generation.run

Judging coverage
----------------

For cells with a target ``alpha`` that report ``miscoverage_overall_ps``, each row also
has ``coverage``, the split conformal ``reference_coverage`` and ``reference_sd`` for the
runs' calibration and test sizes, ``coverage_tolerance`` and ``meets_target``. The
tolerance is two reference standard errors over the seeds, fixed before looking at
results. For confidence intervals on one run's coverage, resample whole patients.

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.validity.coverage_reference

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.validity.patient_bootstrap_interval

Tuning method parameters
------------------------

A method may list candidate values for its constructor parameters:

.. code-block:: yaml

    split: {ratios: [0.6, 0.1, 0.3]}      # training, tune, held-out pool
    redraws: {count: 20}
    methods:
      - name: raps
        class: pyhealth.calib.predictionset.BaseConformal
        params: {score_type: raps}
        tune: {raps_lambda: [0.001, 0.01, 0.1, 1.0], raps_kreg: [1, 2, 5]}

Each candidate is calibrated on one half of the tune (validation) part and scored on the
other half by the method's own adapter. The smallest mean set size wins, and the method
then runs as usual with those values, which the run records as ``tuned_params``. The
calibration and test parts are not used to choose. The split needs a validation part.

.. autofunction:: pyhealth.benchmarks.cpbench.shared.tuning.run_tuned

Generic method wiring
---------------------

Classes are named by dotted import path. A method receives ``alpha`` only if its
constructor accepts it, and ``random_state`` only if it accepts that and the suite
did not fix it, so a method added to PyHealth runs on every compatible dataset
without any change here. A method with no ``alpha`` runs once per seed. Parameters
a method does not accept raise instead of being ignored.

Task parameters that name dataset files
---------------------------------------

Some tasks need a file that ships with the dataset; the PTB-XL tasks take the path of
``scp_statements.csv``. A path differs between machines and would change the
evaluation's identity, so a suite writes ``"@dataset.<attribute>"`` as the parameter's
whole value and the harness reads that attribute once the dataset exists:

.. code-block:: yaml

    task:
      class: pyhealth.tasks.PTBXLHeartbeatMI
      params: {scp_statements_path: "@dataset.scp_statements_path"}

Per-class levels
----------------

A scalar ``alpha`` is a *marginal* level in methods such as LABEL and BaseConformal, and
an array of per-class levels asks for *class-conditional* coverage. A suite cannot write
the array, because the number of classes is known only once the task's labels are loaded.
Give the method ``options: {per_class_alpha: true}`` and the runner turns the grid's scalar
alpha into one level per class:

.. code-block:: yaml

    methods:
      - {name: naive, class: pyhealth.calib.predictionset.LABEL}          # marginal
      - name: label
        class: pyhealth.calib.predictionset.LABEL
        options: {per_class_alpha: true}                                    # per class

Without the option, ``LABEL`` and the naive threshold method are the same method.

Deployment-shift scenarios
--------------------------

A random patient split makes calibration and test exchangeable, the one setting split conformal
prediction guarantees. :class:`~pyhealth.benchmarks.cpbench.scenarios.ShiftSplit` instead holds
out whole groups of patients (hospitals, time periods, recording sites) as the test part and
splits the rest at random into training and calibration, so calibration is source data and
the test part is target data. The gap between nominal and observed coverage then measures the
shift. Groups come from a registered dataset's shift axes (``site`` for eICU and PTB-XL,
``temporal`` for MIMIC-IV), and the split's parameters name the dataset and axis rather than a
path, so the scenario has the same identity on every machine.

.. code-block:: yaml

    split:
      class: pyhealth.benchmarks.cpbench.scenarios.ShiftSplit
      params: {dataset: mimic4, axis: temporal, test_groups: ["2017 - 2019"], ratios: [0.75, 0.25]}

A suite's ``split`` takes either ``ratios`` (a random patient split) or ``params`` (passed to the
split class, with the seed added).

Cells and runs
--------------

Each :class:`~pyhealth.benchmarks.cpbench.protocol.Run` carries its Evaluation, its
``cell`` (dataset, profile, task, model, method and alpha) and its seed. Runs that
differ only in seed share a cell, which is the unit that results are aggregated over.

Aggregating across seeds
------------------------

:func:`~pyhealth.benchmarks.cpbench.protocol.aggregate` returns one row per cell
with the mean, the sample standard deviation (``ddof=1``; NaN for a single run), the
minimum and the maximum of every metric. Nothing is dropped silently:

* failed runs are counted and listed by seed and error type, and a cell with any
  failed or missing run has ``complete=False``;
* a NaN metric value, such as a rate that is undefined on a run, is counted in
  ``n_nan`` and left out of the mean, and a metric that is NaN everywhere stays NaN;
* array metrics are summarised elementwise, and incompatible shapes or non-numeric
  values are flagged with an ``error`` entry.

Error messages are never copied into the rows, the CSV or the JSON: a result's
``error`` text may contain patient data and must not be published, so only
``error_type`` is kept.

Manifests
---------

:func:`~pyhealth.benchmarks.cpbench.protocol.build_manifest` records what produced a
set of results: the suite and its hash, the PyHealth commit and whether the checkout
was modified, the Python, torch and numpy versions, the hardware (GPU classes, CUDA
version, CPU count), the dataset roots with the sizes of their marker files, and every
run's evaluation id, portable id, cell, seed and status.

Evaluation ids contain the dataset root, so the same experiment has different ids on
different machines. The *portable id* leaves out the root, cache directory and worker
count: the same experiment has the same portable id wherever the data is mounted.

Code launched from a copy without a ``.git`` directory can pass its commit in the
``CPBENCH_COMMIT`` (and ``CPBENCH_DIRTY``, ``0`` or ``1``) environment variables.

Results should only be pooled when they come from the same code, library versions and
suite. :func:`~pyhealth.benchmarks.cpbench.protocol.require_comparable` raises
:class:`~pyhealth.benchmarks.cpbench.protocol.ManifestMismatch` otherwise. Different GPU
classes do not block pooling, but they stay recorded in each manifest.

Running a suite
---------------

:func:`~pyhealth.benchmarks.cpbench.protocol.run_suite` runs a list of runs and writes one
JSON record per run, atomically, named by the run's portable id. That makes a long
campaign safe to interrupt and easy to spread over machines:

* **Resume.** A run whose record already says ``success`` is skipped, so a killed job
  restarts where it stopped. Failed runs are retried only with ``retry_failed=True``.
* **Sharding.** ``shard=(i, n)`` runs the runs whose portable id falls in shard ``i`` of
  ``n``. Independent processes, on different GPUs or servers, cover the grid together
  and disjointly, with no coordination.
* **Pooling.** Records match their runs by portable id, so
  :func:`~pyhealth.benchmarks.cpbench.protocol.load_results` combines directories
  written on different machines, and a success in any of them beats a failure.

Each record stores the GPU class the run used. :func:`~pyhealth.benchmarks.cpbench.protocol.write_report`
aggregates the pooled records into ``summary.json``, ``summary.csv`` and
``manifest.json``, and marks any cell whose seeds ran on more than one GPU class
(``mixed_hardware``), since hardware can move numbers the seeds are meant to explain.

A record's ``private`` section holds the raw error text, which may contain patient
data. It never appears in a report, and record files must not be published.

Compatibility matrix
--------------------

PyHealth has no checks between datasets, tasks, models and CP methods, and a hand-kept
compatibility table would rot. :func:`~pyhealth.benchmarks.cpbench.protocol.compat.run_compat`
finds out by running: a *canary suite* (the suite with its first seed, one alpha and every
dataset on its small dev profile) runs each dataset, task, model and method combination once.
Each is recorded as a success or a failure with its error type, and
:func:`~pyhealth.benchmarks.cpbench.protocol.compat.format_matrix` tabulates them. A method
added to PyHealth appears in the matrix with no other change. A failure is a finding, not a
verdict: it can mean an incompatible combination or a bug. The error type is shown; the
message may contain patient data and is not.

Command line
------------

A run can be named entirely by flags, with no suite file: the dataset, the task, one
or more models and one or more CP methods, plus where the data is.

.. code-block:: console

    python -m pyhealth.benchmarks.cpbench run \
        --dataset mimic3 --data /path/to/mimic3 --task MortalityPredictionMIMIC3 \
        --model RNN Transformer --method LABEL ClusterLabel \
        --alpha 0.05 0.1 --seed 0 1 2 --cache cache/ --out runs/

Several models, methods, alphas and seeds run every combination. ``run`` trains each
model once, calibrates each method, writes one record per run to ``--out`` and prints
a table of the results. ``--dataset`` is a registered name or a ``pyhealth.datasets``
class (whose other constructor arguments go in ``--dataset-arg``), and ``--task`` and
``--model`` are names of ``pyhealth.tasks`` and ``pyhealth.models`` classes, so a new
dataset, task or model in PyHealth can be named without any change to CPBench.

.. code-block:: console

    python -m pyhealth.benchmarks.cpbench list-datasets
    python -m pyhealth.benchmarks.cpbench list-methods

``list-methods`` shows the CP methods, the kinds of task each applies to and what each
needs. A method is available once it has an adapter in CPBench.

**Common settings** have their own flags: ``--alpha``, ``--seed``, ``--ratios``,
``--splitter``, ``--redraws``, ``--calibration-fraction``, ``--calibrate-on``,
``--calibration-patients``, ``--metrics``, ``--epochs``, ``--batch-size`` and
``--device``. **Options of particular methods** too: ``--risk`` (SCRIB),
``--target-label-dist`` (LabelShift), ``--weights`` (CovariateLabel), ``--group-key``
(GroupConditionalConformal), ``--per-class-alpha`` (LABEL), ``--ensemble-size`` and
``--folds``. Anything else is a repeatable ``KEY=VALUE`` with the value read as YAML:
``--task-arg``, ``--dataset-arg``, ``--model-arg``, ``--method-arg``,
``--method-option``, ``--tune``, ``--train-arg``, ``--split-arg`` and ``--attribute``.
Prefix the key with a name to apply it to one model or method
(``--model-arg RNN.hidden_dim=64``). ``run --help`` describes each.

**Combinations that cannot work are errors, not silent no-ops.** A method that does
not apply to the task's kind, a flag for a method that was not chosen, a missing
required option, an unknown name or an argument a class does not take each stop the
command with a message saying what to change. Before training, ``run`` also loads the
data, builds the model and passes one batch through it (``--no-preflight`` skips this).

``--save-suite runs.yaml`` writes what the flags describe as a suite file, and
``--suite`` runs a suite file (a path or the name of a packaged suite) in place of the
flags.

.. code-block:: console

    python -m pyhealth.benchmarks.cpbench check  --suite smoke --roots roots.yaml
    python -m pyhealth.benchmarks.cpbench compat --suite suite.yaml --out compat/ --cache cache/
    python -m pyhealth.benchmarks.cpbench run    --suite suite.yaml --out runs/ --cache cache/ --shard 0/8
    python -m pyhealth.benchmarks.cpbench report --suite suite.yaml --out runs/ --also other_runs/ --strict

With a suite file, data roots come from ``--roots`` (a YAML mapping dataset names to
paths) or the ``CPBENCH_ROOT_<NAME>`` and ``CPBENCH_DATA_ROOTS`` variables. The cache
comes from ``--cache`` or ``CPBENCH_CACHE_DIR``. ``run`` refuses to start without a
cache directory, because every run would otherwise rebuild its dataset and model,
which takes hours on large datasets.

``check`` shows whether each dataset root resolves and how many runs are asked for.
``run`` exits with status 1 if any run failed (``--show-errors`` prints why; the
messages may quote the data), and ``report`` with status 2 under ``--strict`` if any
cell is incomplete or ran on mixed hardware. To spread a campaign over GPUs or servers,
start one ``run`` per shard, each with its own ``CUDA_VISIBLE_DEVICES``, and
``report`` over the directories they wrote.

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

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.aggregate

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.flatten

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.write_csv

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.write_json

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.build_manifest

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.write_manifest

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.portable_id

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.compare_manifests

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.require_comparable

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.suite_hash

.. autoexception:: pyhealth.benchmarks.cpbench.protocol.ManifestMismatch

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.run_suite

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.load_results

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.load_records

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.write_report

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.parse_shard

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.shard_of

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.compat.run_compat

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.compat.canary_suite

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.compat.format_matrix

.. autoclass:: pyhealth.benchmarks.cpbench.scenarios.ShiftSplit

.. autofunction:: pyhealth.benchmarks.cpbench.scenarios.patient_groups

.. autofunction:: pyhealth.benchmarks.cpbench.scenarios.available_groups

.. autoclass:: pyhealth.benchmarks.cpbench.protocol.SuiteSpec
    :members:
    :undoc-members:

.. autoclass:: pyhealth.benchmarks.cpbench.protocol.Run
    :members:
    :undoc-members:
