"""Calibration/test re-draws of a held-out pool of patients.

Split conformal coverage is a guarantee over the draw of the calibration set, so one
calibration set per trained model measures it with a lot of noise. With re-draws, a
suite's split yields a training part, an optional validation part and a held-out *pool*;
each re-draw divides the pool's patients into calibration and test, while the trained
model and the pool's model outputs are reused.
"""

import numpy as np


def calibration_rows(
    patient_ids, *, seed, index, calibration_fraction, calibration_patients=None
):
    """Which rows of the pool belong to the calibration part of one re-draw.

    Patients, not rows, are assigned, so a patient's samples stay together. The
    assignment depends only on the set of patient ids, ``seed`` and ``index``, so it
    is the same whether the rows come from the dataset or from cached outputs.

    Args:
        patient_ids: One patient id per pool row.
        seed: The repetition's seed.
        index: The re-draw number.
        calibration_fraction: Share of the pool's patients used for calibration.
        calibration_patients: Optional calibration budget: only this many of that
            share's patients, chosen so that a smaller budget is a subset of a larger
            one. The test part of a re-draw does not depend on the budget.

    Returns:
        Boolean array, True for calibration rows; the other rows are the test part.

    Raises:
        ValueError: If the pool holds fewer than two patients, or the budget exceeds
            the calibration share.

    Examples:
        >>> mask = calibration_rows(
        ...     ["a", "a", "b", "c", "d"], seed=1, index=0, calibration_fraction=0.5
        ... )
        >>> bool(mask[0] == mask[1])  # both rows of patient "a" are on one side
        True
        >>> int(mask.sum()) > 0 and int((~mask).sum()) > 0
        True
    """
    ids = np.asarray([str(patient) for patient in patient_ids])
    patients = np.unique(ids)
    if len(patients) < 2:
        raise ValueError("a re-draw needs at least two patients in the held-out pool")

    count = int(round(calibration_fraction * len(patients)))
    count = min(max(count, 1), len(patients) - 1)
    if calibration_patients is not None:
        if calibration_patients > count:
            raise ValueError(
                f"a budget of {calibration_patients} calibration patients exceeds the "
                f"{count} that calibration_fraction leaves for calibration"
            )
        count = calibration_patients
    order = np.random.default_rng([seed, index]).permutation(len(patients))

    return np.isin(ids, patients[order[:count]])


def budget_rows(patient_ids, *, seed, index, calibration_patients=None):
    """Calibration rows taken from a source part that is used for calibration only.

    All rows, or with a budget those of ``calibration_patients`` patients, chosen from
    (seed, re-draw) so that a smaller budget is a subset of a larger one.

    Raises:
        ValueError: If the budget exceeds the number of patients.

    Examples:
        >>> budget_rows(["a", "a", "b"], seed=0, index=0).tolist()
        [True, True, True]
        >>> int(budget_rows(["a", "a", "b"], seed=0, index=0, calibration_patients=2).sum())
        3
    """
    ids = np.asarray([str(patient) for patient in patient_ids])
    if calibration_patients is None:
        return np.ones(len(ids), dtype=bool)
    patients = np.unique(ids)
    if calibration_patients > len(patients):
        raise ValueError(
            f"a budget of {calibration_patients} calibration patients exceeds the "
            f"{len(patients)} in the source calibration part"
        )
    # A stream of its own, independent of the pool's re-draw.
    order = np.random.default_rng([seed, index, 1]).permutation(len(patients))

    return np.isin(ids, patients[order[:calibration_patients]])
