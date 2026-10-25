"""Build inspectable source distributions and smoke-test an isolated wheel copy."""

from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import zipfile
from process_monitoring.provenance import source_fingerprint

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
VERSION = "0.1.0"
ROOT_FILES = {
    "README.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "MANIFEST.in",
    "pyproject.toml",
    "requirements-validated.txt",
    ".gitignore",
    ".gitattributes",
}
FOLDERS = {
    "src",
    "docs",
    "scripts",
    "tests",
    "examples",
    "research",
    "third_party_licenses",
    ".github",
}
FORBIDDEN = {
    ".pdf",
    ".docx",
    ".xlsx",
    ".csv",
    ".pkl",
    ".pickle",
    ".joblib",
    ".pt",
    ".pth",
    ".onnx",
    ".npy",
    ".npz",
    ".pyc",
    ".zip",
}


def run(arguments):
    result = subprocess.run(
        [sys.executable, *arguments],
        cwd=ROOT,
        env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode:
        raise RuntimeError(
            (result.stdout + result.stderr).replace(str(ROOT), "<project>")
        )
    return result.stdout


def selected_files():
    paths = []
    for name in sorted(ROOT_FILES):
        path = ROOT / name
        if not path.is_file():
            raise ValueError(f"required root file missing: {name}")
        paths.append(path)
    for folder in sorted(FOLDERS):
        for path in sorted((ROOT / folder).rglob("*")):
            if (
                not path.is_file()
                or "__pycache__" in path.parts
                or any(part.endswith(".egg-info") for part in path.parts)
                or path == ROOT / "research/release_audit.json"
            ):
                continue
            paths.append(path)
    return paths


def audit_members(names):
    for name in names:
        path = Path(name)
        if (
            path.is_absolute()
            or ".." in path.parts
            or any(
                p in {"data", "artifacts", ".venv", ".git", "__pycache__"}
                for p in path.parts
            )
        ):
            raise ValueError(f"forbidden archive path: {name}")
        if path.suffix.lower() in FORBIDDEN or path.name.startswith(".env"):
            raise ValueError(f"forbidden archive member: {name}")


def audit_text(paths):
    broken = []
    for path in paths:
        if path.suffix == ".md":
            content = path.read_text(encoding="utf-8")
            for target in re.findall(r"\]\(([^)\s]+)\)", content):
                if (
                    "://" in target
                    or target.startswith("#")
                    or target.startswith("mailto:")
                ):
                    continue
                destination = (path.parent / target.split("#", 1)[0]).resolve()
                if not destination.exists():
                    broken.append(f"{path.relative_to(ROOT)} -> {target}")
        if path.suffix in {".py", ".md", ".json", ".toml", ".yml"}:
            content = path.read_text(encoding="utf-8")
            if re.search(
                r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}",
                content,
            ):
                raise ValueError(f"credential candidate: {path.relative_to(ROOT)}")
    if broken:
        raise ValueError("broken relative links: " + "; ".join(broken))


def main():
    DIST.mkdir(exist_ok=True)
    required = [
        "USER_GUIDE",
        "API",
        "METHODS",
        "DATA",
        "INTEGRATION",
        "VALIDATION",
        "DEVELOPMENT_LOG",
        "RESEARCH_HANDOFF",
        "RELEASE",
        "PLAN",
        "ARCHITECTURE",
        "DEVELOPER_HANDBOOK",
        "MODULE_CATALOG",
        "BENCHMARK_RESULTS",
    ]
    for name in required:
        if not (ROOT / "docs" / f"{name}.md").is_file():
            raise ValueError(f"missing document {name}")
    verification = json.loads((ROOT / "research/verification_summary.json").read_text())
    benchmarks = json.loads((ROOT / "research/benchmarks/results.json").read_text())
    if (
        not benchmarks.get("campaign_complete")
        or len(benchmarks["runs"]) != 31
        or {r["dataset"] for r in benchmarks["runs"]}
        != {
            "hydraulic",
            "ai4i",
            "metropt3",
            "gas_turbine",
            "water_treatment",
            "secom",
        }
    ):
        raise ValueError("the version 0.1.0 benchmark campaign has not finished")
    current = source_fingerprint(ROOT)
    if (
        verification["status"] != "passed"
        or verification["source_fingerprint"] != current
    ):
        raise ValueError("verification must match the current source")
    benchmark_review = None
    if benchmarks["source_fingerprint"] != current:
        review_path = ROOT / "research/benchmark_change_review.json"
        benchmark_review = json.loads(review_path.read_text(encoding="utf-8"))
        if (
            benchmark_review["benchmark_source_sha256"]
            != benchmarks["source_fingerprint"]["sha256"]
            or benchmark_review["verified_source_sha256"] != current["sha256"]
            or benchmark_review["disposition"] != "unaffected_cases_no_rerun"
        ):
            raise ValueError(
                "benchmark source differs without a matching explicit impact review"
            )
    paths = selected_files()
    audit_text(paths)
    run(["-m", "build", "--no-isolation"])
    wheel = DIST / f"process_monitoring_toolkit-{VERSION}-py3-none-any.whl"
    sdist = DIST / f"process_monitoring_toolkit-{VERSION}.tar.gz"
    source_zip = DIST / f"process-monitoring-toolkit-{VERSION}-source.zip"
    target = ROOT / "artifacts/wheel_smoke"
    run(
        [
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--upgrade",
            "--target",
            str(target),
            str(wheel),
        ]
    )
    smoke = """import json,sys,pathlib,numpy as np
sys.path.insert(0,sys.argv[1])
import process_monitoring as pm
assert pathlib.Path(pm.__file__).resolve().is_relative_to(pathlib.Path(sys.argv[1]).resolve())
b=pm.SignalBatch(np.arange(10),np.arange(10).reshape(-1,1),("PT",),units=("Pa",))
m=pm.Monitor(pm.create_detector("bounds",upper=5),threshold=0).fit(b)
r=m.score(b)
assert r.alarms.tolist()==[False]*6+[True]*4
learned=pm.Monitor(pm.create_detector("robust_z")).fit(b)
learned.calibrate(b)
assert learned.score(b).valid.all()
assert len(pm.list_detectors())>=70
print(json.dumps({"import_from_isolated_wheel":True,"detectors":len(pm.list_detectors()),"fit_calibrate_score":True}))
"""
    smoke_result = json.loads(run(["-c", smoke, str(target)]))
    with zipfile.ZipFile(source_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT).as_posix())
    archives = []
    for path in [wheel, sdist, source_zip]:
        if path.suffix == ".gz":
            with tarfile.open(path) as archive:
                members = [m.name for m in archive.getmembers() if m.isfile()]
        else:
            with zipfile.ZipFile(path) as archive:
                members = archive.namelist()
        audit_members(members)
        archives.append(
            {
                "file": path.name,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "members": members,
            }
        )
    report = {
        "schema": "process-monitoring.release-audit.v1",
        "status": "passed",
        "source_fingerprint": current,
        "benchmark_source_sha256": benchmarks["source_fingerprint"]["sha256"],
        "benchmark_change_review": benchmark_review,
        "archives": archives,
        "wheel_smoke": smoke_result,
        "raw_data_included": False,
        "remote_publication": False,
        "relative_markdown_links": "passed",
        "credential_pattern_scan": "passed",
    }
    for destination in [
        ROOT / "research/release_audit.json",
        DIST / "release-audit.json",
    ]:
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "passed",
                "archives": [
                    {k: a[k] for k in ["file", "bytes", "sha256"]} for a in archives
                ],
                "wheel_smoke": smoke_result,
            }
        )
    )


if __name__ == "__main__":
    main()
