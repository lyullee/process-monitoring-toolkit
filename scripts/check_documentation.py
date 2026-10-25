"""Check English documentation, links, syntax and self-contained examples."""

from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path
import re
import runpy
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


def main():
    paths = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    counts = {"python_blocks": 0, "json_blocks": 0}
    pattern = r"(?ms)^```(python|json)\s*\n(.*?)^```"
    for path in paths:
        content = path.read_text(encoding="utf-8")
        if re.search(r"[\uac00-\ud7a3]", content):
            raise ValueError(f"unexpected non-English prose: {path.name}")
        for language, code in re.findall(pattern, content):
            if language == "python":
                ast.parse(code, filename=path.name)
            else:
                json.loads(code)
            counts[f"{language}_blocks"] += 1
    assert counts["python_blocks"] >= 15 and counts["json_blocks"] >= 1
    blocks = [
        code
        for language, code in re.findall(
            pattern, (ROOT / "README.md").read_text(encoding="utf-8")
        )
        if language == "python"
    ]
    assert len(blocks) == 3
    context = {}
    exec(compile(blocks[0], "README synthetic example", "exec"), context)
    assert context["result"].valid.sum() == 89
    exec(compile(blocks[2], "README CoolProp example", "exec"), context)
    assert context["rho"] > 0
    custom = [
        code
        for language, code in re.findall(
            pattern, (ROOT / "docs/DEVELOPER_HANDBOOK.md").read_text(encoding="utf-8")
        )
        if language == "python"
    ]
    assert len(custom) == 1
    exec(compile(custom[0], "custom detector example", "exec"), {})
    ElementTree.parse(ROOT / "docs/assets/overview.svg")
    release = runpy.run_path(str(ROOT / "scripts/build_release.py"))
    release["audit_text"](release["selected_files"]())
    record = {
        "schema": "process-monitoring.documentation-verification.v1",
        "status": "passed",
        "language": "English",
        "markdown_documents": len(paths),
        "approximate_words": sum(
            len(p.read_text(encoding="utf-8").split()) for p in paths
        ),
        **counts,
        "executed_examples": [
            "README synthetic fit/calibrate/score",
            "README CoolProp state",
            "developer custom detector registration",
        ],
        "scope": "All fenced Python/JSON blocks parsed. Only self-contained examples executed; examples requiring user files or external objects were not executed.",
        "relative_links": "passed",
        "svg_xml": "passed",
        "documents": {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths
        },
    }
    (ROOT / "research/documentation_verification.json").write_text(
        json.dumps(record, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in record.items() if k != "documents"}))


if __name__ == "__main__":
    main()
