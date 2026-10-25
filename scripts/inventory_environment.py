"""Record dependency versions and notices without redistributing dependency code."""

from __future__ import annotations
import importlib.metadata as md
import json, hashlib, re
from pathlib import Path
from process_monitoring.provenance import environment_record, source_fingerprint
from process_monitoring.registry import list_detectors

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = {
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "joblib",
    "cloudpickle",
    "coolprop",
    "statsmodels",
    "pyod",
    "combo",
    "torch",
    "stumpy",
    "scikit-image",
    "xgboost",
}


def main():
    records = []
    pins = []
    notices = ROOT / "third_party_licenses"
    notices.mkdir(exist_ok=True)
    for distribution in sorted(
        md.distributions(), key=lambda d: d.metadata["Name"].casefold()
    ):
        metadata = distribution.metadata
        name = metadata["Name"]
        if name.casefold() == "process-monitoring-toolkit":
            continue
        record = {
            "name": name,
            "version": distribution.version,
            "license_expression": metadata.get("License-Expression"),
            "legacy_license_field": metadata.get("License"),
            "homepage": metadata.get("Home-page"),
            "project_urls": metadata.get_all("Project-URL", []),
            "retained_license_files": [],
        }
        if name.casefold() in PRIMARY:
            candidates = []
            for entry in distribution.files or []:
                path = Path(str(entry))
                base = path.name.casefold()
                if (".dist-info" in str(path) or len(path.parts) < 4) and any(
                    token in base
                    for token in [
                        "license",
                        "licence",
                        "copying",
                        "copyright",
                        "notice",
                    ]
                ):
                    source = Path(distribution.locate_file(entry))
                    if source.is_file() and source.stat().st_size < 2_000_000:
                        candidates.append(source)
            for index, source in enumerate(candidates):
                try:
                    content = source.read_text(encoding="utf-8")
                except UnicodeError:
                    continue
                dest = notices / (
                    re.sub(r"[^a-z0-9_-]", "_", name.casefold()) + f"_{index:02d}.txt"
                )
                dest.write_text(content, encoding="utf-8", newline="\n")
                record["retained_license_files"].append(
                    {
                        "path": dest.relative_to(ROOT).as_posix(),
                        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                    }
                )
        records.append(record)
        pins.append(f"{name}=={distribution.version}")
    (ROOT / "research/environment.json").write_text(
        json.dumps(environment_record(), indent=2), encoding="utf-8"
    )
    (ROOT / "research/dependency_licenses.json").write_text(
        json.dumps(
            {
                "schema": "process-monitoring.dependency-inventory.v1",
                "distributions": records,
                "scope": "installed verification environment; dependency code is not bundled",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (ROOT / "requirements-validated.txt").write_text(
        "# Recorded verification environment. Install the matching CPU Torch wheel from its official index first.\n"
        + "\n".join(pins)
        + "\n",
        encoding="utf-8",
    )
    (ROOT / "research/detectors.json").write_text(
        json.dumps(
            {"schema": "process-monitoring.registry.v1", "detectors": list_detectors()},
            indent=2,
        ),
        encoding="utf-8",
    )
    (ROOT / "research/source_fingerprint.json").write_text(
        json.dumps(source_fingerprint(ROOT), indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "distributions": len(records),
                "detectors": len(list_detectors()),
                "license_text_files": len(list(notices.glob("*.txt"))),
            }
        )
    )


if __name__ == "__main__":
    main()
