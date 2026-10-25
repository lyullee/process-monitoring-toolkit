# Development and decision record

Date: 2026-10-25, Asia/Seoul. Later changes must append their evidence and update the machine-readable state.

## Data-first foundation

Six official UCI archives were acquired, ZIP-checked and fingerprinted. Raw data and source-page evidence were placed outside the distributable source set. Metadata DOI values are taken from the retrieved official records; an initial manually entered water-treatment DOI was corrected to 10.24432/C5FS4C before the published catalog was generated.

Actual parsing changed several assumptions. The hydraulic dataset has only 21 fully nominal four-component cycles. Water-treatment rows contain missing markers despite the current landing-page flag. MetroPT timestamps show a 10 s median interval. SECOM has no completely observed row. These observations determine loader and evaluation behavior instead of trusting catalog-level task descriptions blindly.

The Tennessee Eastman API request returned 403 and the official landing page required bot verification. HAI displayed conflicting license descriptions. These sources were left unacquired; no permissively described mirror was substituted.

## Contracts before model comparisons

The input object enforces exact shapes, unique channels, an ordered clock and explicit validity. Measurements, labels, modes and source metadata are separate. Causal feature windows preserve episode/gap boundaries. Default pipeline fitting, calibration and scoring are separate operations. Refitting and incremental updates invalidate a previously estimated threshold.

Review found that Boolean masks could otherwise broadcast from one column across multiple channels; construction was tightened and a regression test added. Stateful seasonal/ARIMA fitting was restricted to one contiguous usable episode instead of joining disjoint experimental segments.

## Library integration findings

The first detector test campaign produced 71 passes and two failures. PyOD SOD attempted to construct 20 neighbors from an eight-row query population; FeatureBagging lacked its additional `combo` dependency. `combo` was made an explicit optional dependency.

The query-population behavior exposed a broader live-monitoring issue. Empirical and local-density algorithms can change earlier query scores when later queries are supplied together. ECOD/COPOD are now called per query; SOD/SOS/LOCI/ROD use a fixed reference plus one current query. Prefix-invariance tests were added rather than increasing the test batch merely to avoid the neighbor failure.

scikit-learn 1.9 warned that SVC's probability option was deprecated. The adapter now uses explicit `CalibratedClassifierCV` around SVC. The MLP execution smoke test can reach its iteration budget without convergence; this warning is retained as a training-limit observation and is not interpreted as a converged performance result.

Independent genetic centroid initialization, fuzzy rules, distribution tails, causal lag regression, incremental learners, neural families, image/spectral features and deterministic diffusion query statistics extend the modular coverage. Architecture-family names are documented without claiming publication-specific reproduction.

## Runtime and integration

Streaming uses bounded feature buffers and independent state per source. It resets histories on invalid input, new episodes/modes and declared excessive gaps. Batch/stream comparisons exercise that behavior.

PRISM 0.6.8 accepted exported frames and mappings and reproduced the SI pressure value through its actual normalizer. A current lh2dt `ObservationTable` preserved a missing-value mask through the adapter. Both SAGA request payloads passed the pinned public schema classes without calling an LLM.

Setup initially requested lh2dt_models 0.1.2 from PyPI and found only 0.1.1 available. The contract check therefore uses exact public source commit b2f276333c1b1793c39f25763703d196d36742ec, installed into an ignored target. This difference between source and package-index availability is retained in the integration guide.

The optional station HAZOP URL and the current SAGA route do not match in the reviewed public sources. The connection guide records the mismatch and the supported explanation route. Full-service runtime coupling is not inferred from payload validation.

## Reproducibility and public distribution

Git publication review identified a cross-platform record issue: Windows-generated documentation and retained notices could have CRLF bytes while Git stored canonical LF bytes. The source files already used LF, so executable fingerprints were unaffected. Text checkout rules now retain LF, notice inventories hash their LF-encoded outputs, and documentation/report generation uses LF. The final publication check compares recorded document and notice hashes against actual Git blobs, as well as checking remote commit identity. License wording is unchanged by newline normalization.

### Documentation expansion for public research handoff

The initial short introduction was expanded into an English repository landing page with a project-authored SVG overview, capability and learning-regime tables, an executable synthetic example, installation extras, integration boundaries and a contextualized result excerpt. The English user guide now follows the application lifecycle rather than listing function names alone.

Two additional documents explain module ownership and execution semantics (`ARCHITECTURE.md`) and extension/maintenance procedures (`DEVELOPER_HANDBOOK.md`). The methods reference adds implementation-specific score definitions, normalization, phase/history assumptions and calibration meaning. Generated module and benchmark reports use English headings and interpretations, including weak outcomes and the preserved reference-budget failures.

This revision changes documentation, report generation and release assets, not the measured package implementation or dataset partitions. The recorded 117-test/31-experiment evidence keeps its original source identity. Documentation links, Python example syntax, generated inventories, package contents and publication candidates are checked again before upload.

Final boundary review found that explicit mode changes reset streaming state but were not yet checked by generic batch windows and cumulative statistics. Both paths now enforce the same observed-mode boundary. Additional tests cover window warmup after a change, batch/stream EWMA parity and phase-reference training rejection across modes. Streaming quality masks now reject broadcasting as strictly as batch masks.

The full-reference ECOD/COPOD campaign completed 19 cases but exceeded the intended exploratory CPU budget during the compressor comparison. That partial evidence is retained. The final campaign caps the normal fitting reference of those two methods at a fixed, deterministic 512 rows and scores all query rows. It records the changed fitting population explicitly; the cap was selected for computation cost, without inspecting the unfinished compressor method's discrimination metrics. Other model references and dataset partitions are unchanged.

The first cap selected raw rows before window generation and consequently left no valid compressor training windows under the declared gap policy. Both failed records are preserved. Reference selection now occurs after causal feature generation and full normal-training scaling, so it cannot break source histories. A dedicated regression checks the reference rows, scaler and usable output count. This is a benchmark orchestration correction, not a change to the public detector implementation.

Code and explanatory prose are independently authored. External code is imported through declared dependencies; original datasets, documentation snapshots, source evidence and trained artifacts are not vendored. Dataset attribution and external notices remain part of the distributable documentation.

The final verification report records the authoritative test counts, environment, benchmark outcomes and distribution audit. A source hash identifies the tested implementation. Any implementation change after a benchmark requires a documented scope decision or rerun of affected checks.
