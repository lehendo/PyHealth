"""Copy patient record fields onto a task's samples, for subgroup analysis."""

from pyhealth.tasks import BaseTask


class WithSampleAttributes(BaseTask):
    """A task whose samples also carry fields read from each patient's record.

    ``attributes`` maps a new sample field to ``"table.column"``: the value of
    ``column`` in the patient's first ``table`` event, as text, or ``"unknown"`` when
    the patient has none. The fields are not model inputs; they serve as subgroups
    (``subgroup_key``, ``group_key``). Everything else is the wrapped task.

    Examples:
        >>> from pyhealth.tasks import MortalityPredictionMIMIC4
        >>> task = WithSampleAttributes(MortalityPredictionMIMIC4(), {"subgroup": "patients.gender"})
        >>> task.task_name
        'MortalityPredictionMIMIC4'
    """

    # The wrapped task lives in a slot so that it stays out of ``vars(self)``, which
    # PyHealth hashes into the task cache name (an object there would change it on
    # every run). Its own attributes are listed instead.
    __slots__ = ("_task",)

    def __init__(self, task, attributes):
        if not attributes:
            raise ValueError("attributes must name at least one field")
        for field, source in attributes.items():
            if not isinstance(source, str) or source.count(".") != 1 or not all(source.split(".")):
                raise ValueError(f"attribute {field!r} must be 'table.column', got {source!r}")
            if field == "patient_id" or field in task.input_schema or field in task.output_schema:
                raise ValueError(f"attribute field {field!r} is already used by the task")
        self._task = task
        self.task_name = task.task_name
        self.input_schema = task.input_schema
        self.output_schema = task.output_schema
        self.wrapped_task = f"{type(task).__module__}.{type(task).__qualname__}"
        self.wrapped_params = dict(vars(task))
        self.sample_attributes = dict(attributes)

    def pre_filter(self, df):
        """The wrapped task's filter."""
        return self._task.pre_filter(df)

    def __call__(self, patient):
        """The wrapped task's samples with the attribute fields added."""
        samples = self._task(patient)
        if not samples:
            return samples
        values = {}
        for field, source in self.sample_attributes.items():
            table, column = source.split(".")
            events = patient.get_events(event_type=table)
            value = events[0].attr_dict.get(column) if events else None
            values[field] = "unknown" if value is None or value == "" else str(value)
        for sample in samples:
            clash = values.keys() & sample.keys()
            if clash:
                raise ValueError(f"the task's samples already have {sorted(clash)}")
        return [{**sample, **values} for sample in samples]
