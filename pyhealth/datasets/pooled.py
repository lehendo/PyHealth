"""Several EHR datasets read as one, for training on some sites and testing on others."""

from typing import Any, Mapping, Optional

import dask.dataframe as dd

from .base_dataset import BaseDataset


class PooledDataset(BaseDataset):
    """The events of several datasets, with each patient id prefixed by its site.

    Patient ``"123"`` of the site ``"eicu"`` becomes ``"eicu:123"``. Each site keeps
    its own tables and columns, so a task sees which kind of record it was given
    from the event types. A split on the id prefix holds out whole sites.

    Args:
        sources: Site name to its dataset: ``{"dataset": <class name in
            pyhealth.datasets>, **constructor arguments}``. At least two.
        dataset_name: Name used in the cache.
        dev: Keep about 1000 patients, split evenly between the sites.
        cache_dir: Cache directory, shared with the sites' datasets.
        num_workers: Workers of every dataset.

    Examples:
        >>> from pyhealth.datasets import PooledDataset
        >>> dataset = PooledDataset({
        ...     "mimic4": {"dataset": "MIMIC4EHRDataset", "root": "/data/mimiciv",
        ...                "tables": ["diagnoses_icd"]},
        ...     "eicu": {"dataset": "eICUDataset", "root": "/data/eicu",
        ...              "tables": ["diagnosis"]},
        ... })
    """

    def __init__(
        self,
        sources: Mapping[str, Mapping[str, Any]],
        dataset_name: str = "pooled",
        dev: bool = False,
        cache_dir: Optional[str] = None,
        num_workers: int = 1,
    ):
        from pyhealth import datasets

        if len(sources) < 2:
            raise ValueError("sources must name at least two sites")
        for site, source in sources.items():
            if not site or ":" in site:
                raise ValueError(f"site names must be nonempty without ':', got {site!r}")
            if "dataset" not in source or "root" not in source:
                raise ValueError(f"site {site!r} needs a dataset and a root")
        super().__init__(
            root="|".join(f"{s}={v['dataset']}@{v['root']}" for s, v in sources.items()),
            tables=[f"{s}.{t}" for s, v in sources.items() for t in v.get("tables", [])],
            dataset_name=dataset_name,
            config_path=None,
            dev=dev,
            cache_dir=cache_dir,
            num_workers=num_workers,
        )
        self.sub_datasets = {}
        for site, source in sources.items():
            arguments = {key: value for key, value in source.items() if key != "dataset"}
            # a member that fixes its own tables (ChestXray14Dataset) must not be given any
            if arguments.get("tables"):
                arguments["tables"] = list(arguments["tables"])
            else:
                arguments.pop("tables", None)
            self.sub_datasets[site] = getattr(datasets, source["dataset"])(
                cache_dir=str(self.cache_dir), dev=dev, num_workers=num_workers, **arguments
            )

    def load_data(self) -> dd.DataFrame:
        """Every site's events, patient ids prefixed with the site name."""
        frames = []
        for site, dataset in self.sub_datasets.items():
            events = dataset.load_data()
            if self.dev:  # the later limit on all patients could drop a whole site
                share = 1000 // len(self.sub_datasets)
                kept = events["patient_id"].unique().head(share, npartitions=-1).tolist()
                events = events[events["patient_id"].isin(kept)]
            frames.append(events.assign(patient_id=f"{site}:" + events["patient_id"].astype(str)))
        return dd.concat(frames, axis=0, join="outer")
