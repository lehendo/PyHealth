"""Report which CPBench datasets resolve to a valid data root on this machine.

Roots come from ``CPBENCH_ROOT_<NAME>`` variables or the YAML file named by
``CPBENCH_DATA_ROOTS``. Nothing is loaded; each root is only checked for existence and
for the dataset's marker file.

Usage:
    CPBENCH_DATA_ROOTS=/path/to/roots.yaml python -m examples.cpbench.check_data_roots
"""

from pyhealth.benchmarks.cpbench.registry import check_roots, load_specs


def main() -> None:
    specs = load_specs()
    for name, (ok, detail) in check_roots(specs=specs).items():
        status = "ok     " if ok else "MISSING"
        print(f"{status} {name:<12} {specs[name].modality:<8} {detail}")


if __name__ == "__main__":
    main()
