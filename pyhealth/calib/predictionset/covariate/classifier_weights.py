"""Likelihood-ratio weights from a classifier, for covariate-shift conformal prediction.

Paper:
    Tibshirani, Ryan J., Rina Foygel Barber, Emmanuel Candes, and Aaditya Ramdas.
    "Conformal Prediction Under Covariate Shift." Advances in Neural Information
    Processing Systems 32 (2019). Section 2.3: the likelihood ratio is estimated by
    "logistic regression or random forests", fitted to the calibration covariates
    (class 0) and the test covariates (class 1); the weight is the odds
    ``p / (1 - p)`` of the estimated test-class probability, clipped to
    ``[0.01, 0.99]``.
"""

from typing import Callable, Tuple

import numpy as np

__all__ = ["fit_classifier", "fit_classifier_weights", "weights_from_classifier"]


def fit_classifier(
    cal_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    classifier: str = "logistic",
    random_state=None,
    **classifier_kwargs,
):
    """Fit the calibration-versus-test classifier (calibration is class 0).

    Args:
        cal_embeddings: Calibration covariates, shape ``(n, d)``.
        test_embeddings: Test covariates, shape ``(m, d)``.
        classifier: ``"logistic"`` (scikit-learn ``LogisticRegression``) or
            ``"forest"`` (``RandomForestClassifier``).
        random_state: Seed of the random forest.
        **classifier_kwargs: Passed to the scikit-learn classifier. Logistic
            regression defaults to ``max_iter=1000`` so that it converges.

    Returns:
        The fitted scikit-learn classifier.

    Examples:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> model = fit_classifier(rng.normal(size=(50, 2)), rng.normal(1.0, 1.0, size=(50, 2)))
        >>> model.predict_proba(np.zeros((1, 2))).shape
        (1, 2)
    """
    cal = np.asarray(cal_embeddings, dtype=np.float64)
    test = np.asarray(test_embeddings, dtype=np.float64)
    if cal.ndim != 2 or test.ndim != 2 or cal.shape[1] != test.shape[1]:
        raise ValueError("embeddings must be (n, d) and (m, d) arrays with the same d")
    if not len(cal) or not len(test):
        raise ValueError("need at least one calibration and one test point")
    if classifier == "logistic":
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression(**{"max_iter": 1000, **classifier_kwargs})
    elif classifier == "forest":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(**{"random_state": random_state, **classifier_kwargs})
    else:
        raise ValueError(f"classifier must be 'logistic' or 'forest', got {classifier!r}")
    model.fit(
        np.concatenate([cal, test]),
        np.concatenate([np.zeros(len(cal)), np.ones(len(test))]),
    )
    return model


def weights_from_classifier(
    model, clip: Tuple[float, float] = (0.01, 0.99)
) -> Tuple[Callable, Callable]:
    """Turn a fitted classifier into ``(reference, weight)`` callables.

    Args:
        model: A classifier from :func:`fit_classifier`.
        clip: Bounds for the estimated test-class probability.

    Returns:
        ``(reference, weight)``: the first returns ones, the second the odds
        ``p / (1 - p)`` of the clipped test-class probability.

    Examples:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> model = fit_classifier(rng.normal(size=(50, 2)), rng.normal(1.0, 1.0, size=(50, 2)))
        >>> reference, weight = weights_from_classifier(model)
        >>> reference(np.zeros((2, 2))).tolist()
        [1.0, 1.0]
    """
    low, high = clip
    if not 0.0 <= low < high < 1.0:
        raise ValueError(f"clip must satisfy 0 <= low < high < 1, got {clip!r}")

    def weight(data):
        data = np.atleast_2d(np.asarray(data, dtype=np.float64))
        probability = np.clip(model.predict_proba(data)[:, 1], low, high)
        return probability / (1.0 - probability)

    def reference(data):
        return np.ones(len(np.atleast_2d(data)))

    return reference, weight


def fit_classifier_weights(
    cal_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    classifier: str = "logistic",
    clip: Tuple[float, float] = (0.01, 0.99),
    random_state=None,
    **classifier_kwargs,
) -> Tuple[Callable, Callable]:
    """Fit a calibration-versus-test classifier and return its odds as weights.

    The classifier sees covariates only, never labels of the prediction task. One
    fit gives the weight of every calibration point and of every new test point.
    The class prior only rescales the odds, which conformal prediction ignores
    (Tibshirani et al. 2019, Remark 3).

    The two returned callables have the form of :func:`fit_kde`'s output, so they
    can be passed to :class:`CovariateLabel` as ``kde_cal`` and ``kde_test``. The
    first returns ones, the second the weights, so their ratio is the weight.

    Args:
        cal_embeddings: Calibration covariates, shape ``(n, d)``.
        test_embeddings: Test covariates, shape ``(m, d)``.
        classifier: ``"logistic"`` or ``"forest"``.
        clip: Bounds for the estimated test-class probability. The paper clips to
            ``[0.01, 0.99]`` because the estimate was sometimes exactly 1.
        random_state: Seed of the random forest.
        **classifier_kwargs: Passed to the scikit-learn classifier.

    Returns:
        ``(reference, weight)``, each mapping an ``(k, d)`` array to ``k`` values.

    Examples:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> cal = rng.normal(0.0, 1.0, size=(300, 2))
        >>> test = rng.normal(1.0, 1.0, size=(300, 2))
        >>> reference, weight = fit_classifier_weights(cal, test)
        >>> bool(weight(np.array([[2.0, 2.0]]))[0] > weight(np.array([[-2.0, -2.0]]))[0])
        True
        >>> reference(np.zeros((3, 2))).tolist()
        [1.0, 1.0, 1.0]
    """
    model = fit_classifier(cal_embeddings, test_embeddings, classifier, random_state, **classifier_kwargs)
    return weights_from_classifier(model, clip)
