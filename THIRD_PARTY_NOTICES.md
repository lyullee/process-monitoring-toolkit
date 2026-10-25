# Third-party notices and attribution

The toolkit imports external libraries through their public Python interfaces. It does not present those implementations as project-authored code. A source-only distribution of this project does not contain their compiled wheels, model weights or original datasets.

## Primary runtime dependencies

| Dependency | Role | Upstream license / source |
|---|---|---|
| NumPy | Numerical arrays | BSD-3-Clause; https://numpy.org/ |
| SciPy | Scientific numerical operations | BSD-3-Clause with bundled-component notices; https://scipy.org/ |
| pandas | Declared tabular input | BSD-3-Clause; https://pandas.pydata.org/ |
| scikit-learn | Classical estimators and metrics | BSD-3-Clause; https://scikit-learn.org/ |
| joblib / cloudpickle | Scientific runtime dependency and trusted local serialization | Respective upstream notices; https://github.com/joblib/joblib and https://github.com/cloudpipe/cloudpickle |
| CoolProp | Thermodynamic states | MIT; https://github.com/CoolProp/CoolProp |
| statsmodels | ARIMA and exploratory STL | BSD-3-Clause; https://www.statsmodels.org/ |
| PyOD | Optional anomaly estimators | BSD-2-Clause; https://github.com/yzhao062/pyod |
| combo | Optional FeatureBagging support | BSD-2-Clause; https://github.com/yzhao062/combo |
| PyTorch | Neural-network operations | Distribution-specific multiple-license expression; https://github.com/pytorch/pytorch |
| STUMPY | Optional subsequence distances | BSD-3-Clause; https://github.com/stumpy-dev/stumpy |
| scikit-image | Optional image descriptors | BSD-3-Clause; https://scikit-image.org/ |
| XGBoost | Optional boosted-tree classification | Apache-2.0; https://github.com/dmlc/xgboost |

`research/dependency_licenses.json` records the installed distributions, exact versions and detected license metadata. `third_party_licenses/` retains discovered license texts for the primary optional/runtime components. Those texts are preserved as legal notices; they are not project-authored explanatory material. A future binary, container or vendored distribution needs an audit of the actual bundled components and their notices.

## Datasets

The six acquired UCI sources declared CC BY 4.0. Their creators, titles, DOI links, official download locations and hashes are recorded in `research/datasets.json`. The data is used under its own terms, not relicensed under MIT. Project transformations include completed-cycle summaries, within-cycle averaging, deterministic row selection, explicit train-only imputation and derived evaluation summaries. Preserve attribution and identify those changes when sharing derived data or results. Original data is excluded from source releases even when its stated terms permit attributed sharing.

## Connected projects

lyullee's h2station, lh2dt, PRISM, SAGA and PSA projects remain separate software. The toolkit's adapters and protocol tests do not relicense those projects or their downstream models. Pinned external schemas/packages used in local integration checks remain in ignored artifact directories. Exact tested versions and source commits are recorded in `research/integration_contracts.json`.

## Scope of review

The inventory documents observed package metadata, official data terms and distribution contents. It is not a legal opinion or a guarantee covering patents, third-party data rights, organizational ownership or every future use. Project maintainers must have authority to license their contributions. If an external asset requires attribution or other notices, those conditions remain in force regardless of whether the asset is directly bundled.
