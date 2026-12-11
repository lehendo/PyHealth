"""One chest X-ray finding as a binary task over ChestX-ray14 and MIMIC-CXR pooled as two sites."""

from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Union

import polars as pl

from pyhealth.data import Patient
from pyhealth.tasks.base_task import BaseTask

__all__ = ["CrossSiteChestXrayBinary"]

# ChestX-ray14 label column -> the CheXpert-labeler column of MIMIC-CXR for the same finding
_CHEXPERT_COLUMN = {
    "atelectasis": "atelectasis",
    "cardiomegaly": "cardiomegaly",
    "consolidation": "consolidation",
    "edema": "edema",
    "effusion": "pleural effusion",
    "pneumonia": "pneumonia",
    "pneumothorax": "pneumothorax",
}
_FRONTAL = {"PA", "AP"}
_UNCERTAIN = ("drop", "positive", "negative")


class CrossSiteChestXrayBinary(BaseTask):
    """One finding, one frontal image per sample, for ChestX-ray14 and MIMIC-CXR as two sites.

    Meant for :class:`~pyhealth.datasets.PooledDataset` with the sites ``chestxray14``
    (:class:`~pyhealth.datasets.ChestXray14Dataset`) and ``mimic_cxr``
    (:class:`~pyhealth.datasets.MIMIC4CXRDataset` with the ``metadata`` and ``chexpert``
    tables). The site of a patient is the part of its id before ``":"``.

    The two sites label the finding differently: ChestX-ray14 by text mining of reports,
    MIMIC-CXR by the CheXpert labeler (one label per study, shared by its images). The
    CheXpert labeler gives 1.0 (positive), 0.0 (negative), -1.0 (uncertain) or blank (not
    mentioned). Blank and 0.0 are negative; ``uncertain`` decides about -1.0.

    Each sample has:
        - ``patient_id``: the site-prefixed patient id.
        - ``image``: path of the image.
        - ``label``: 1 when the finding is present, else 0.

    Args:
        disease: ChestX-ray14 label column; one of
            ``atelectasis``, ``cardiomegaly``, ``consolidation``, ``edema``, ``effusion``,
            ``pneumonia``, ``pneumothorax``.
        images_dir: Folder with MIMIC-CXR images named ``<dicom_id>.jpg``. ``None`` uses the
            ``image_path`` of the dataset's metadata table.
        frontal_only: Keep only frontal (PA, AP) MIMIC-CXR images, as ChestX-ray14 has only
            frontal views. Defaults to True.
        uncertain: What to do with CheXpert's uncertain label: ``"drop"`` the image
            (default), or count it as ``"positive"`` or ``"negative"``.

    Examples:
        >>> task = CrossSiteChestXrayBinary(disease="effusion")
        >>> task.task_name
        'CrossSiteChestXrayBinary'
    """

    task_name: str = "CrossSiteChestXrayBinary"
    input_schema: ClassVar[Dict[str, Any]] = {"image": ("image", {"mode": "L"})}
    output_schema: ClassVar[Dict[str, str]] = {"label": "binary"}

    def __init__(
        self,
        disease: str = "effusion",
        images_dir: Optional[Union[str, Path]] = None,
        frontal_only: bool = True,
        uncertain: str = "drop",
    ) -> None:
        if disease not in _CHEXPERT_COLUMN:
            raise ValueError(f"disease must be one of {sorted(_CHEXPERT_COLUMN)}, got {disease!r}")
        if uncertain not in _UNCERTAIN:
            raise ValueError(f"uncertain must be one of {_UNCERTAIN}, got {uncertain!r}")
        self.disease = disease
        self.images_dir = None if images_dir is None else str(images_dir)
        self.frontal_only = bool(frontal_only)
        self.uncertain = uncertain
        super().__init__()

    def _label(self, value: Any) -> Optional[int]:
        """The binary label of one CheXpert value, or None when the image is dropped."""
        if value is None or (isinstance(value, float) and value != value):
            return 0
        value = float(value)
        if value == 1.0:
            return 1
        if value == -1.0:
            return None if self.uncertain == "drop" else int(self.uncertain == "positive")
        return 0

    def __call__(self, patient: Patient) -> List[Dict[str, Any]]:
        """Samples of one patient, from the table of its site.

        Raises:
            ValueError: If the patient's site is neither ``chestxray14`` nor ``mimic_cxr``.
        """
        site = str(patient.patient_id).split(":", 1)[0]
        if site == "chestxray14":
            return self._chestxray14(patient)
        if site == "mimic_cxr":
            return self._mimic_cxr(patient)
        raise ValueError(f"unknown site {site!r}; expected 'chestxray14' or 'mimic_cxr'")

    def _chestxray14(self, patient: Patient) -> List[Dict[str, Any]]:
        events = patient.get_events(event_type="chestxray14", return_df=True)
        return [
            {
                "patient_id": patient.patient_id,
                "image": row["chestxray14/path"],
                "label": int(float(row[f"chestxray14/{self.disease}"])),
            }
            for row in events.iter_rows(named=True)
        ]

    def _mimic_cxr(self, patient: Patient) -> List[Dict[str, Any]]:
        images = patient.get_events(event_type="metadata", return_df=True)
        if images.height == 0:
            return []
        labels = patient.get_events(event_type="chexpert", return_df=True)
        column = f"chexpert/{_CHEXPERT_COLUMN[self.disease]}"
        label_of_study = {
            str(row["chexpert/study_id"]): row[column]
            for row in labels.iter_rows(named=True)
        }
        samples = []
        for row in images.iter_rows(named=True):
            study = str(row["metadata/study_id"])
            if study not in label_of_study:
                continue
            if self.frontal_only and str(row["metadata/viewposition"]).upper() not in _FRONTAL:
                continue
            label = self._label(label_of_study[study])
            if label is None:
                continue
            if self.images_dir is None:
                path = row["metadata/image_path"]
            else:
                path = str(Path(self.images_dir) / f"{row['metadata/dicom_id']}.jpg")
            samples.append({"patient_id": patient.patient_id, "image": path, "label": label})
        return samples
