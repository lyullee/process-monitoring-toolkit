"""Execute bounded software checks and preserve outputs for later review."""

from __future__ import annotations
import json, os, subprocess, sys, time
from pathlib import Path
from xml.etree import ElementTree
from process_monitoring.provenance import source_fingerprint, environment_record

ROOT = Path(__file__).resolve().parents[1]


def main():
    commands = [
        (
            "pytest",
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "--junitxml=research/test-results.xml",
            ],
        ),
        (
            "lint",
            [
                sys.executable,
                "-m",
                "ruff",
                "check",
                "--select",
                "F401,F841,E9",
                "src",
                "scripts",
                "tests",
                "examples",
            ],
        ),
        (
            "format",
            [
                sys.executable,
                "-m",
                "ruff",
                "format",
                "--check",
                "src",
                "scripts",
                "tests",
                "examples",
            ],
        ),
        ("dependencies", [sys.executable, "-m", "pip", "check"]),
        ("example", [sys.executable, "examples/python_api.py"]),
        ("cli", [sys.executable, "-m", "process_monitoring.cli", "list"]),
    ]
    records = []
    log = []
    for name, command in commands:
        started = time.perf_counter()
        result = subprocess.run(
            command,
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        output = (result.stdout + result.stderr).replace(str(ROOT), "<project>")
        log.append(f"=== {name} ===\n{output}\n")
        records.append(
            {
                "check": name,
                "exit_code": result.returncode,
                "elapsed_s": time.perf_counter() - started,
            }
        )
        print(json.dumps(records[-1]), flush=True)
    junit = ElementTree.parse(ROOT / "research/test-results.xml").getroot()
    suites = [junit] if junit.tag == "testsuite" else list(junit.iter("testsuite"))
    for suite in suites:
        suite.attrib.pop("hostname", None)
    ElementTree.ElementTree(junit).write(
        ROOT / "research/test-results.xml", encoding="utf-8", xml_declaration=True
    )
    counts = {
        key: sum(int(s.attrib.get(key, 0)) for s in suites)
        for key in ["tests", "failures", "errors", "skipped"]
    }
    summary = {
        "schema": "process-monitoring.verification.v1",
        "source_fingerprint": source_fingerprint(ROOT),
        "environment": environment_record(),
        "test_counts": counts,
        "commands": records,
        "status": "passed" if all(r["exit_code"] == 0 for r in records) else "failed",
    }
    (ROOT / "research/test-execution.txt").write_text("\n".join(log), encoding="utf-8")
    (ROOT / "research/verification_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return 0 if summary["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
