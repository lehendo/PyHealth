"""Novel-class task variants: the held-out class reaches the test part of a SiteSplit and nowhere else."""

import types

import numpy as np
import pytest

import pyhealth.tasks as tasks
from pyhealth.benchmarks.cpbench.scenarios import SiteSplit
from pyhealth.tasks.isic2019_classification import _ISIC8
from pyhealth.tasks.novelty import (
    COVID_CLASSES,
    ISIC_CLASSES,
    NOVELTY_TASKS,
    TUEV_CLASSES,
    NoveltyMixin,
)


def _patient(pid, label):
    event = types.SimpleNamespace(path=f"/img/{pid}.png", label=label)
    return types.SimpleNamespace(patient_id=pid, get_events=lambda event_type=None: [event])


def test_one_task_per_class_with_unique_names_exported_from_the_package():
    names = [t.__name__ for t in NOVELTY_TASKS]
    assert len(names) == len(set(names)) == 4 + 8 + 6
    for name in names:
        assert getattr(tasks, name).__name__ == name
    assert "COVID19CXRClassificationNovelViralPneumonia" in names
    assert "COVID19CXRClassificationNovelLungOpacity" in names
    assert "ISIC2019ClassificationNovelMEL" in names and "EEGEventsTUEVNovelGPED" in names


def test_task_name_matches_the_class_and_the_schema_is_inherited():
    for cls in NOVELTY_TASKS:
        assert cls.task_name == cls.__name__
        assert issubclass(cls, NoveltyMixin)
    covid = tasks.COVID19CXRClassificationNovelNormal
    assert covid.output_schema == tasks.COVID19CXRClassification.output_schema


def test_the_class_lists_match_the_base_tasks():
    assert tuple(name for name, _ in ISIC_CLASSES) == _ISIC8
    assert [v for _, v in TUEV_CLASSES] == list(range(6))
    assert [n for n, _ in COVID_CLASSES] == ["COVID", "Lung Opacity", "Normal", "Viral Pneumonia"]


def test_novel_samples_get_the_novel_site_and_a_known_placeholder_label():
    task = tasks.COVID19CXRClassificationNovelViralPneumonia()
    known = task(_patient("a", "Normal"))[0]
    novel = task(_patient("b", "Viral Pneumonia"))[0]
    assert known["patient_id"] == "known:a" and known["disease"] == "Normal"
    assert novel["patient_id"] == "novel:b"
    assert novel["disease"] == "COVID"                      # the first class that is not the novel one
    assert novel["image"] == "/img/b.png"


def test_the_placeholder_is_never_the_novel_class():
    for cls in NOVELTY_TASKS:
        assert cls.placeholder_label != cls.novel_label


def test_a_site_split_holds_out_exactly_the_novel_class():
    task = tasks.COVID19CXRClassificationNovelLungOpacity()
    classes = ["COVID", "Lung Opacity", "Normal", "Viral Pneumonia"]
    rng = np.random.default_rng(0)
    labels = [classes[i] for i in rng.integers(0, 4, 400)]
    samples = [task(_patient(f"p{i}", label))[0] for i, label in enumerate(labels)]
    patient_to_index = {}
    for index, sample in enumerate(samples):
        patient_to_index.setdefault(sample["patient_id"], []).append(index)
    train, validation, calibration, test = SiteSplit(["novel"], ratios=(0.6, 0.1, 0.3), seed=1).split_indices(patient_to_index)
    novel_rows = {i for i, label in enumerate(labels) if label == "Lung Opacity"}
    assert set(test.tolist()) == novel_rows
    for part in (train, validation, calibration):
        assert not novel_rows & set(part.tolist())
        assert len(part) > 0
    assert len(train) + len(validation) + len(calibration) + len(test) == 400


def test_the_mixin_leaves_other_fields_alone():
    class Base:
        def __call__(self, patient):
            return [{"patient_id": patient, "disease": "A", "extra": 1}]

    class Task(NoveltyMixin, Base):
        label_key, novel_label, placeholder_label = "disease", "A", "B"

    out = Task()("z")[0]
    assert out == {"patient_id": "novel:z", "disease": "B", "extra": 1}
