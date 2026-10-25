# Release preparation and terms

Project-written code and documentation use MIT terms. Third-party libraries retain their own licenses; datasets retain their creators' conditions. `THIRD_PARTY_NOTICES.md`, `third_party_licenses/` and `research/dependency_licenses.json` record the checked dependency environment. Attribution for acquired datasets is in `research/datasets.json` and `docs/DATA.md`.

No legal guarantee follows from public hosting, changed wording or use of an open-source library. This release uses independently written implementation and explanations, imported dependencies and separately obtained data. Before a commercial or regulated release, review the intended combination, patent/trademark obligations, contractual restrictions and any newly added material in its actual use context.

## Build and audit

```powershell
.venv\Scripts\python scripts/inventory_environment.py
.venv\Scripts\python scripts/run_verification.py
.venv\Scripts\python scripts/build_release.py
```

The release script builds a wheel, an sdist and a source-only research ZIP, then examines archive members and installs the wheel into an ignored isolated target. It checks that imports resolve to the wheel copy, that a configured detector can fit/calibrate/score and that the registry is available. It records archive hashes, inventories and smoke-test results in `research/release_audit.json` and `dist/release-audit.json`.

The research ZIP contains source, tests, examples, documentation, CI configuration, aggregate research records and required notices. The wheel contains the installable API and license material. The sdist contains the project/build sources and research documentation. Dataset archives, raw/processed signals, source-page caches, third-party project snapshots, virtual environments, model weights, prediction artifacts and credentials are excluded.

The archive-hash audit is a separate sidecar, excluded from archives to avoid a self-referential hash. Preserve `dist/release-audit.json` next to the three released archives, or keep the tracked `research/release_audit.json` alongside the published source tree.

Software tests must match the current source fingerprint. Benchmarks preserve their original source fingerprint. If a later change cannot affect the recorded cases, an explicit hash-bound impact review in `research/benchmark_change_review.json` may document why rerunning those cases is unnecessary. The build rejects mismatched evidence without that review. An affected model, representation, data or evaluation change requires rerunning the affected experiment.

The audit detects prohibited paths/extensions, missing required documents, broken relative Markdown links and selected accidental secret patterns. It is a bounded inspection of these files, not a general proof that every possible legal or security concern is absent. Dependency code and pretrained weights are not bundled.

## Publishing later

The public repository is [lyullee/process-monitoring-toolkit](https://github.com/lyullee/process-monitoring-toolkit). Initialize Git only in this project directory, preserving `.gitignore`; do not initialize from its parent workspace containing unrelated material. Review `git status --short --ignored`, the source ZIP inventory and external notices before publishing. Add only the reviewed source files. The release builder does not create a remote repository or upload source automatically; publication is a separate, explicitly authorized Git step.

### Reusable authenticated publishing workflow

For continued development, Git and the official GitHub CLI provide a direct publishing path. A browser's signed-in session is separate from command-line authentication. Authenticate the intended GitHub account once, review the requested authorization, and let the CLI use the operating system's credential store:

```bash
gh auth login --hostname github.com --git-protocol https --web
gh auth setup-git --hostname github.com
gh auth status
```

Where supported, `--expiring` requests automatically refreshed credentials. Confirm the actual account and secure storage in `gh auth status`; do not assume a requested credential property was granted. Never put a token in a remote URL, source file, tracked environment file or pasted issue/comment. Do not overwrite another project's identity or remote settings without reviewing them.

For a reviewed change, stage its specific files, inspect the staged diff, create a descriptive commit and push the intended branch. A public repository does not require raw data or trained artifacts to reproduce a documented protocol; preserve their official acquisition instructions and hashes instead.

```bash
git diff --cached --stat
git diff --cached --check
git commit -m "Describe the reviewed change"
git push origin main
gh run list --repo lyullee/process-monitoring-toolkit
```

Publication verification compares the local and remote commit identity and checks the hosted workflow result. A push accepted by GitHub does not imply that CI has passed. Retain a clean local checkout and record any remote-only fixes before continuing research.

The checked-in CI workflow runs tests, lint, formatting and package builds on a fresh hosted environment. A locally passing workflow specification is not evidence that remote CI has run. Record the actual remote run URL after publication. CPU/GPU, operating-system and optional-library differences require their own qualification.

## Version policy

Version 0.1.0 is a research API. Preserve versioned JSON schemas; reject unknown configuration keys. Changes to time, quality, threshold or score interpretation require explicit release notes and regression evidence. Serialized Python artifacts may execute code and require trusted origins; hashes detect corruption relative to a trusted recipe, not authenticity of an untrusted publisher.
