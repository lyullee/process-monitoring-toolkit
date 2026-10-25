# Methods, coverage and claim boundaries

## Meaning of the toolkit's scores

A score describes how strongly an observation departs from the configured reference. Different families have different score units. A threshold comparison is not automatically a calibrated probability of failure. A high contribution from a channel identifies a statistical discrepancy, not a proven physical root cause. A labeled classifier can output a learned normal-versus-fault probability, but the model's calibration and its transfer to another asset require separate evaluation.

## Executable families

| Family | Executable coverage | Required learning |
|---|---|---|
| Engineering rules | Bounds and weighted fuzzy membership rules | Explicit physical settings |
| Reference statistics | Standard/robust Z, EWMA, two-sided CUSUM, shrinkage Mahalanobis, parametric tails | Normal-reference estimation |
| Periodic references | Seasonal position templates and standardized residuals | Normal cycles and known phase convention |
| Subspace | PCA SPE/T2, lag-embedded dynamic PCA, incremental PCA | Normal multivariate reference |
| Clusters | K-means, fuzzy C-means, medoids, Gaussian mixture, evolutionary centroid initialization | Representative reference data |
| Neighbors and isolation | kNN distance, novelty LOF, One-Class SVM, Isolation Forest, SGD One-Class SVM | Normal or declared training population |
| Optional library algorithms | ECOD, COPOD, HBOS, ABOD, LODA, SOD, SOS, LOCI, CBLOF, feature bagging, PCA, ROD, INNE | As declared by the upstream model and adapter |
| Regression | ARD, Bayesian ridge, ridge residuals; lagged multivariate forecasts | Reference pairs or causal histories |
| Classical classifiers | Decision tree, random forest, extra trees, SVC, kNN, MLP, histogram gradient boosting, optional XGBoost | Normal and fault labels |
| Reconstruction | Dense, sparse, denoising and variational autoencoders; LSTM window reconstruction | Normal examples |
| Generative | GAN latent reconstruction/discriminator statistics and denoising diffusion | Normal examples |
| Temporal prediction | RNN, LSTM, GRU, causal CNN, residual CNN/ResNet, dilated CNN/TCN, Transformer, CNN-LSTM | Normal causal sequences |
| Relational/spatial | Graph convolution, masked graph attention, GraphSAGE-type aggregation, ConvLSTM | Explicit topology or spatial layout and sequences |
| Graph representation | Local/global graph contrast and frozen normal embedding-distance scoring | Explicit adjacency and normal graph sequences |
| Subsequence novelty | STUMPY distance to fixed normal univariate reference windows | Normal reference subsequences |
| Score fusion | Standardized mean/max/median ensemble | Fitted constituent references |

The executable registry is the authoritative list of supported names. Architecture-family labels denote the implemented construction, not an assertion that a named research publication was reproduced exactly. The graph models are compact temporal prediction baselines, not certified process causal models. The generic evolutionary initializer is not a reproduction of a publication-specific genetic clustering study.

## Current libraries and method selection

The evaluated environment uses the versions recorded in `research/environment.json` and `requirements-validated.txt`. Maintained public APIs are preferred to copied implementations. PyOD provides alternative empirical and density scores; STUMPY provides a tested subsequence-distance implementation; scikit-learn supplies classical learners; PyTorch supplies neural operations; statsmodels supplies ARIMA/STL; CoolProp supplies thermodynamic properties.

Version recency does not prove detection improvement. The exploratory benchmark keeps robust statistics, PCA and Isolation Forest as baselines and compares optional methods on the same named partitions. Hyperparameter choices are not optimized against the reported test set. Future model selection must use development/calibration data and preserve a fresh confirmation set.

The reviewed PyPI DeepOD release 0.4.1 declares an old Torch upper bound below 1.13.1. It is not installed into the current environment; adding it without an independently resolved environment would risk changing the runtime contract. Foundation forecasters and pretrained weights are not automatically downloaded. An external predictor can provide aligned expected measurements to the residual interface after its own licensing and performance review.

## Causal use

Feature windows end at the observation being scored. Neural forecasts use only the earlier rows in a complete window. The sequence reconstruction model outputs an error only at the final row, when the full window is available. Centered offline decomposition is explicitly marked noncausal.

Some library methods calculate query-population statistics. For ECOD/COPOD, this adapter calls upstream scoring with one query at a time. For SOD/SOS/LOCI/ROD, it supplies a frozen training reference plus the current query. This prevents later query rows from changing an earlier decision. The reference-query path is computationally more expensive; batch-library timing cannot be substituted for its live inference timing.

Statistical phase models and ARIMA require an uninterrupted training episode. Window models check episode and declared gap boundaries. `max_gap_s=None` leaves the maximum permissible interval to the caller; it does not certify regular sampling. Supplying an actual sampling/gap policy is recommended for operational time series.

## Online adaptation and transfer

Incremental updates are restricted to explicit normal-confirmed data. An update invalidates the threshold, which must be recalibrated independently. Automatically treating every unalarmed row as healthy can gradually absorb a developing fault; that feedback loop is not implemented.

Warm-start Autoencoder training preserves the original representation and begins additional optimization from existing weights. The user must preserve channel meaning/order/units. The model must be evaluated on held-out data from the destination asset. Arbitrary cross-domain transfer and meta-learning are research tasks, not automatically successful behaviors of this API.

## Transferable preprocessing

Numerical windows, spectral entropy, frequency summaries, STFT, feature selection and exact-clock fusion support general process signals. Optional HSV, local binary patterns and Gabor features support numerical image descriptors. Text embeddings, spectroscopy readings, and external image encoders may be attached as explicitly aligned feature batches.

Physical data-acquisition procedures such as chromatography, radiography and medical scanning are not software detectors. Their hardware measurements may supply features; the toolkit does not claim to reproduce laboratory equipment or biomedical diagnostic validation. Specialized social-fraud, handwriting-forensics, and medical task performance is outside the process benchmarks.

## Numerical definitions and interpretation

The expressions below describe this implementation's score construction. An application must retain the configured aggregation, scaling and representation when interpreting a threshold. Symbols refer to transformed feature rows where the matrix pipeline applies preprocessing; they are not automatically raw SI measurements.

### Signed engineering margins

For channel/feature j with lower bound L, upper bound U and positive scale a, the bounds score is the largest signed normalized violation:

$$s(x)=\max_j\left\{(L_j-x_j)/a_j,\ (x_j-U_j)/a_j\right\}.$$

An interior point can have a negative score. With threshold zero, only a strictly positive violation alarms. An absent side uses an unbounded limit. The scale establishes the relative importance and numerical units of margins; it is not fitted from normal data. If summaries are supplied, the rule acts on those summaries.

### Standard and robust deviations

`zscore` estimates training means and sample standard deviations. `robust_z` uses a training median and 1.4826022185 times the median absolute deviation. Both impose a positive `scale_floor` to prevent division by a zero estimated scale. The per-feature contribution is the absolute standardized difference.

`aggregation="max"` emphasizes the largest channel departure; `mean` averages departures; `l2` uses their Euclidean norm. Changing aggregation changes dimensional sensitivity and threshold meaning. Robust estimation reduces some contamination sensitivity but does not establish that the reference population is healthy.

### Accumulated deviations

EWMA updates a standardized signed state as `state = alpha*z + (1-alpha)*state` and scores its largest absolute channel value. Smaller alpha retains longer history and changes response delay. The implementation starts the state at zero for an independent segment; it does not automatically use a textbook steady-state control-limit correction.

Two-sided CUSUM maintains positive and negative accumulators with a configurable nonnegative allowance. A persistent small shift can accumulate while isolated reversals may cancel/reset part of the evidence. Its threshold and allowance must be evaluated together against actual sampling, reference quality and desired delay. Both EWMA and CUSUM reset at declared temporal boundaries.

### Covariance and PCA

`gaussian` estimates a shrinkage covariance using `ShrunkCovariance` and returns the squared Mahalanobis departure. The regularization trades covariance detail against a more stable reference. Its score is not automatically a chi-square probability under arbitrary process distributions.

PCA projects a transformed feature row onto the fitted subspace. Squared prediction error, Q, measures reconstruction residual; T2 measures retained-coordinate departure relative to retained variances. This implementation's `spe` and `t2` scores normalize those statistics by their mean normal-training values, with a floor. `combined` sums the two normalized statistics. It does not substitute an unverified analytical limit for empirical calibration.

Dynamic PCA constructs complete lag windows, flattens them in a declared order, fits a training scaler and applies the same subspace statistics. It can represent temporal relationships absent from independent pointwise PCA. Increasing context increases feature dimension and reference requirements; it does not automatically improve generalization.

### Clustering, distance and density

Cluster methods measure departure from the learned normal grouping using their declared score. A cluster can represent an operating regime or an artifact of feature scale; it is not automatically a fault class. Fuzzy memberships describe relative grouping under the configured model. Genetic centroid initialization searches a candidate population under its stated objective and budget; it is not a proof of a global optimum.

Nearest-neighbor, novelty LOF, one-class, isolation and density methods make different assumptions about the reference population. A remote point under one geometry can be ordinary under another. Record whether the implementation scores against a frozen reference or changes with the query population. The optional adapter layer preserves the tested causal contract rather than assuming every upstream batch API already has it.

### Regression and temporal forecasting

Feature regression requires an explicit target column; remaining transformed columns predict that target. ARD and Bayesian ridge supply different regularization/uncertainty constructions, but a residual still inherits model misspecification and input quality.

Lag regression uses normalized earlier rows in a completed window to predict its endpoint. It scales endpoint residuals by fitted normal-training prediction error with a floor and takes the largest absolute component. ARIMA freezes fitted parameters and advances a causal state filter during scoring. A fresh independent segment starts from the declared frozen-model state rather than being silently linked to another experiment.

Neural forecasting learns the endpoint from past rows using the configured recurrent, convolutional, attention or graph architecture. Normalization, context length, optimizer budget and data volume are part of the evaluated method. A larger neural family can fit poorly or learn an irrelevant reference despite executing correctly.

### Reconstruction and generative scores

Autoencoders learn a normal representation and use reconstruction discrepancy at inference. Sparse, denoising and variational variants alter training constraints or latent construction. A variational latent model does not make its final monitoring score a certified probability of physical failure.

The GAN module combines its configured latent reconstruction search and learned discriminator statistics. Inference optimizes the query's latent representation while preserving learned network weights. Diffusion trains noise prediction over an explicit schedule and uses deterministic query perturbations for repeatable discrepancy scoring. The implementation does not claim calibrated sample likelihood or superiority over simpler baselines.

Graph prediction and graph contrast require a supplied adjacency matching the signal channels. GraphSAGE-type aggregation and masked graph attention are compact temporal monitoring baselines in this toolkit. Deep Graph Infomax-style local/global contrast learns graph representations, then uses distance from the frozen normal embedding reference. Correlation structure or supplied adjacency is not a verified physical causal model.

### Classification and score fusion

Classifiers return `1 - P(normal)` using the declared normal-class label. The estimator must see that class and another class during fitting. Probabilities inherit the training distribution, class prevalence and calibration properties. SVC uses explicit cross-validated probability calibration in the library adapter; other classifiers' probability quality requires its own assessment.

`ScoreEnsemble` fits each matrix detector, obtains its normal-reference score median and interquartile scale, normalizes component scores and combines them by mean, maximum or median. The ensemble's final operating threshold is still calibrated separately. Correlated component models do not provide independent evidence merely because their scores are averaged.

### Calibration and physical closure

Empirical threshold calibration selects the configured upper quantile using the `higher` convention. At an exact equality, the pipeline's strict `score > threshold` comparison does not alarm. The quantile is a finite-reference operating choice, not a guarantee about future conditions or an automatic multiple-testing correction across many assets.

The mass interval residual is inventory change minus the trapezoidal integral of declared net boundary flow. Energy closure similarly subtracts transported enthalpy, heat and shaft work from internal-energy change. Sign conventions and output units are defined in the API. The first interval result is undefined. An omitted flow path, thermal lag, pressure-basis error or property-domain failure can dominate the residual; quantify those uncertainties before assigning a physical cause.

## Independent sources and maintained implementations

- [scikit-learn anomaly/novelty detection](https://scikit-learn.org/stable/modules/outlier_detection.html)
- [scikit-learn model selection](https://scikit-learn.org/stable/model_selection.html)
- [PyOD repository and algorithm references](https://github.com/yzhao062/pyod)
- [PyTorch neural-network operations](https://docs.pytorch.org/docs/stable/nn.html)
- [statsmodels time-series documentation](https://www.statsmodels.org/stable/tsa.html)
- [STUMPY documentation](https://stumpy.readthedocs.io/en/latest/)
- [scikit-image feature documentation](https://scikit-image.org/docs/stable/api/skimage.feature.html)
- [CoolProp high-level API](https://coolprop.org/coolprop/HighLevelAPI.html)
- [Deep Graph Infomax](https://arxiv.org/abs/1809.10341)
- [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [XGBoost documentation](https://xgboost.readthedocs.io/en/stable/)

External implementations remain attributed dependencies. Project-written modules, explanations, fixtures and orchestration are maintained separately from those implementations.
