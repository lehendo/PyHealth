"""Landmark variants of the eICU in-hospital mortality task: same cohort rule, a different observation window."""

from pyhealth.tasks import (
    InHospitalMortality6hEICU, InHospitalMortality12hEICU, InHospitalMortality24hEICU,
    InHospitalMortality48hEICU, InHospitalMortality72hEICU,
)


def test_windows_and_names():
    for cls, hours in ((InHospitalMortality6hEICU, 6), (InHospitalMortality12hEICU, 12), (InHospitalMortality24hEICU, 24),
                       (InHospitalMortality48hEICU, 48), (InHospitalMortality72hEICU, 72)):
        assert cls.WINDOW_MINUTES == hours * 60
        assert cls.task_name == f"InHospitalMortality{hours}hEICU" and cls.__name__ == cls.task_name


def test_schemas_are_inherited_and_the_base_task_is_unchanged():
    assert InHospitalMortality72hEICU.input_schema == InHospitalMortality24hEICU.input_schema
    assert InHospitalMortality72hEICU.output_schema == {"mortality": "binary"}
    assert InHospitalMortality24hEICU.WINDOW_MINUTES == 24 * 60
    assert issubclass(InHospitalMortality6hEICU, InHospitalMortality24hEICU)


def test_a_shorter_stay_is_left_out_of_a_later_landmark():
    import types

    def patient(left_icu_minutes):
        stay = types.SimpleNamespace(attr_dict={"patienthealthsystemstayid": "h1", "unitvisitnumber": "1", "age": "60", "hospitaldischargestatus": "Alive",
                                                "unitdischargeoffset": str(left_icu_minutes), "unitdischargestatus": "Alive"})
        return types.SimpleNamespace(patient_id="p", get_events=lambda event_type=None, **kw: [stay] if event_type == "patient" else [])

    short = patient(30 * 60)            # left the ICU after 30 hours
    assert InHospitalMortality48hEICU().__call__(short) == []          # not in the ICU at the 48 h landmark
    assert InHospitalMortality72hEICU().__call__(short) == []
