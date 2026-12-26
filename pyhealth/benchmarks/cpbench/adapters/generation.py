"""Conformal language modeling of next-visit code generation."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prediction_cache_path,
    prepare_evaluation,
    require_protocol,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import save_predictions
from pyhealth.benchmarks.cpbench.shared.reuse import patient_ids
from pyhealth.calib.generation import (
    GenerationRecord,
    jaccard_similarity,
    length_normalized_quality,
)
from pyhealth.datasets import get_dataloader

GENERATION_METRICS = (
    "miscoverage_overall_ps",
    "set_size",
    "samples_drawn",
    "abstention_rate",
    "any_admissible_rate",
)
SAMPLING = {"num_samples": 20, "top_k": 50, "top_p": 0.95, "max_new_tokens": 64}
JUDGE = {"threshold": 0.3, "code_chars": 3}


def _settings(given, defaults, name):
    unknown = set(given or {}) - set(defaults)
    if unknown:
        raise ValueError(f"unknown {name} settings: {sorted(unknown)}")
    return {**defaults, **(given or {})}


def _truncate(codes, chars):
    return [code[:chars] if chars else code for code in codes]


def make_record(generated, threshold, code_chars):
    """Turn one patient's samples into a :class:`GenerationRecord`.

    Codes are compared by their first ``code_chars`` characters (3 gives the ICD
    category); a sample is admissible when its Jaccard overlap with the recorded
    visit is at least ``threshold``.

    Examples:
        >>> record = make_record(
        ...     {"candidates": [["I10", "E119"], ["Z00"]], "log_probs": [-1.0, -2.0],
        ...      "lengths": [3, 2], "reference": ["I10", "E11"]}, 0.5, 3)
        >>> record.admissible.tolist()
        [True, False]
    """
    candidates = [_truncate(c, code_chars) for c in generated["candidates"]]
    reference = _truncate(generated["reference"], code_chars)
    quality = [
        length_normalized_quality(p, n)
        for p, n in zip(generated["log_probs"], generated["lengths"])
    ]
    return GenerationRecord.from_samples(
        candidates,
        quality,
        jaccard_similarity,
        lambda candidate: jaccard_similarity(candidate, reference) >= threshold,
    )


def _patient_seed(seed, patient_id):
    digest = hashlib.sha256(f"{seed}|{patient_id}".encode()).hexdigest()
    return int(digest[:8], 16)


# new patients between saves: sampling a large pool takes hours
SAVE_EVERY = 500


# judged samples of this process, by (samples file, judge, patient)
_JUDGED: dict = {}


def _judged(generated, patients, judge, samples_file):
    """Each patient's record; judging does not depend on the level or the re-draw."""
    if samples_file is None:
        return [make_record(g, **judge) for g in generated]
    records = []
    settings = (str(samples_file), judge["threshold"], judge["code_chars"])
    for patient, sample in zip(patients, generated):
        held = _JUDGED.get((*settings, patient))
        if held is None or held[0] != sample["log_probs"]:  # not these samples
            held = (sample["log_probs"], make_record(sample, **judge))
            _JUDGED[(*settings, patient)] = held
        records.append(held[1])
    return records


def _generate(model, dataset, sampling, seed, store, save=lambda: None):
    """Samples for every patient of ``dataset``, adding new ones to ``store``."""
    patients = patient_ids(dataset)
    if all(patient in store for patient in patients):  # reading them takes minutes
        return [store[patient] for patient in patients]
    rows, new = [], 0
    for batch in get_dataloader(dataset, 1, shuffle=False):
        patient = str(batch["patient_id"][0])
        if patient not in store:
            store[patient] = model.sample_next_visit(
                batch["visits"], seed=_patient_seed(seed, patient), **sampling
            )[0]
            new += 1
            if new % SAVE_EVERY == 0:
                save()
        rows.append(store[patient])
    return rows


def run(evaluation: Evaluation, cache_dir: Path | None) -> Result:
    """Calibrate conformal language modeling on generated next visits and score it.

    The model must offer ``sample_next_visit`` (``GPT2``); the task gives one sample
    per patient with at least two visits. ``method.options`` takes ``sampling``
    (``num_samples``, ``top_k``, ``top_p``, ``max_new_tokens``) and ``judge``
    (``threshold``, ``code_chars``). Each patient is sampled once per trained model,
    with a seed from their id, and cached for re-draws and other settings.

    Metrics: ``miscoverage_overall_ps`` (test patients whose set holds no admissible
    visit), ``set_size``, ``samples_drawn``, ``abstention_rate`` and
    ``any_admissible_rate`` (the best any set could do with these samples).

    Examples:
        >>> result = run(evaluation, cache_dir=None)  # doctest: +SKIP
    """
    options = deepcopy(evaluation.params["method"].get("options", {}))
    unknown = options.keys() - {"calibration_kwargs", "sampling", "judge"}
    if unknown:
        raise TypeError(f"unsupported method options: {sorted(unknown)}")
    if options.get("calibration_kwargs"):
        raise ValueError("conformal language modeling takes no calibration_kwargs")
    sampling = _settings(options.get("sampling"), SAMPLING, "sampling")
    judge = _settings(options.get("judge"), JUDGE, "judge")
    names = list(evaluation.params["metrics"])
    unknown = set(names) - set(GENERATION_METRICS)
    if unknown:
        raise ValueError(
            f"unknown generation metrics: {sorted(unknown)}; choose from {GENERATION_METRICS}"
        )

    require_protocol(evaluation.params["protocol"], order="dataset", feedback="none")

    params, splits, model = prepare_evaluation(
        evaluation, required=("calibration", "test"), cache_dir=cache_dir
    )
    if not hasattr(model, "sample_next_visit"):
        raise ValueError("this method needs a model with sample_next_visit, such as GPT2")
    seed = params["protocol"].get("seed", 0)

    path, store = None, {}
    if cache_dir is not None:
        key = Evaluation(
            {
                **{k: params[k] for k in ("dataset", "task", "model")},
                "split": params["protocol"]["split"],
                "seed": seed,
                "sampling": sampling,
            }
        ).id
        path = Path(cache_dir) / "cpbench" / "predictions" / "generation" / f"{key}.json"
        if path.exists():
            store = json.loads(path.read_text())
    known = len(store)

    def save():
        if path is not None and len(store) > known:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(store))
            temporary.replace(path)

    model.eval()
    with torch.no_grad():
        calibration = _generate(model, splits["calibration"], sampling, seed, store, save)
        test = _generate(model, splits["test"], sampling, seed, store, save)
    save()

    predictor = params["method"]["class"](**params["method"].get("params", {}))
    predictor.calibrate(
        _judged(calibration, patient_ids(splits["calibration"]), judge, path)
    )
    missed, sizes, drawn, possible = [], [], [], []
    for record in _judged(test, patient_ids(splits["test"]), judge, path):
        out = predictor.predict(record)
        missed.append(not record.admissible[out["indices"]].any())
        sizes.append(len(out["indices"]))
        drawn.append(out["drawn"])
        possible.append(record.admissible.any())

    values = {
        "miscoverage_overall_ps": np.mean(missed),
        "set_size": np.mean(sizes),
        "samples_drawn": np.mean(drawn),
        "abstention_rate": float(predictor.abstained),
        "any_admissible_rate": np.mean(possible),
    }
    metadata = {
        "n_calibration_patients": len(calibration),
        "n_test": len(test),
        "abstained": bool(predictor.abstained),
        "thresholds": None
        if predictor.config is None
        else [float(v) if np.isfinite(v) else str(v) for v in predictor.config],
    }
    result = Result("success", {name: float(values[name]) for name in names}, metadata)

    if cache_dir is not None:
        artifact = prediction_cache_path(dict(evaluation.params), cache_dir)
        save_predictions(
            {"missed": np.array(missed), "set_size": np.array(sizes), "drawn": np.array(drawn)},
            artifact,
        )
        result = replace(result, artifact=artifact)

    return result
