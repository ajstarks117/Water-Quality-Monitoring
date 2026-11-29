# Water Quality Monitoring and Explainable Assessment

## Project overview

This project combines official CPCB surface-water observations, a frozen five-class classifier, SHAP explanations, configurable parameter rules, and a React dashboard. It supports exploratory assessment and investigation. It does not issue regulatory compliance decisions or certify water as safe for a particular use.

The research problem is how to present model predictions and measured parameter evidence together when an index class, individual limits, or an external agency's assessment disagree. The dashboard accepts pH, dissolved oxygen (DO), biochemical oxygen demand (BOD), and fecal coliform (FC). The frozen pipeline derives `log10(max(FC, 1))`. Parameter rules are evaluated independently from model prediction.

Project objectives:

1. Join and document CPCB observations without inventing unmatched measurements.
2. Generate a reproducible, project-specific WQI score and five-class target.
3. Compare baseline models using metrics that account for class imbalance.
4. Explain model outputs with class-specific SHAP values.
5. Present model and parameter evidence in a responsive dashboard with investigation priorities.

The contribution is an integrated and tested assessment workflow, not a new classification algorithm. Its model evaluation measures agreement with project-generated labels, not independent regulatory ground truth.

## Dataset, source, and licensing

The project selected CPCB surface-water monitoring data from the National Water Data Portal (NWDP), covering Maharashtra and Uttar Pradesh. The documented source set comprises physical, biological, and chemical CSVs for both states. Biological and chemical records are joined on station and exact acquisition timestamp. Physical records are left-joined so unmatched measurements remain missing instead of removing observations.

The documented labeled dataset contains **3,287 observations and 70 columns**, dated from **1 January through 30 December 2021**. Original source CSVs are excluded from Git and are not redistributed here. Permission to redistribute the six specific files has not been confirmed. Check the portal and supplying agency's reuse terms before obtaining or publishing source data.

See [`data/README.md`](data/README.md), [`Docs/dataset_decision.md`](Docs/dataset_decision.md), [`Docs/cleaning_decisions.md`](Docs/cleaning_decisions.md), and [`Docs/data_dictionary.md`](Docs/data_dictionary.md) for acquisition, join, cleaning, and schema details.

### Model attributes

| Attribute | Meaning | Unit | Role |
|---|---|---|---|
| Potential of Hydrogen (pH) | Acidity or alkalinity | pH scale | Raw input |
| Dissolved oxygen (DO) | Dissolved oxygen concentration | mg/L | Raw input |
| Biochemical Oxygen Demand (BOD) | Oxygen demand from biodegradable matter | mg/L | Raw input |
| Fecal Coliform (FC) | Indicator bacteria count | MPN/100 mL | Raw input |
| Log10 Fecal Coliform | `log10(max(FC, 1))` | log10 MPN/100 mL | Derived feature |

Station, location, time, WQI score, and target labels are excluded from model inputs. WQI score is excluded to prevent direct target leakage.

## Research literature

The workbook [`Docs/Group 5 CP Literature Survey.xlsx`](Docs/Group%205%20CP%20Literature%20Survey.xlsx) supplied the initial literature list. The following studies were checked against publication records and are relevant to this work:

| Study | Approach | Relevance and limitation |
|---|---|---|
| Madni et al. (2023), *Water* [1] | H2O AutoML, alternative missing-data treatments, and SHAP for water potability | Shows that imputation affects tabular classification. Its binary target differs from this project's five-class surface-water target. |
| Rezk et al. (2024), *Processes* [2] | Ensemble classifiers with SHAP and LIME | Supports pairing predictions with explanations. Explanation does not itself supply regulatory interpretation. |
| Nallakaruppan et al. (2024), *Scientific Reports* [3] | Classifier comparison with SHAP and LIME | Motivates interpreting outputs in the context of each dataset and target. Results from other waters do not establish transfer performance here. |
| Liu et al. (2019), *Sustainability* [4] | LSTM temporal prediction at a Yangtze River station | Forecasting differs from this project's single-sample classification and retrospective trend views. |
| Kandel and Shakya (2025), *International Journal on Engineering Technology* [5] | Regression for CCME-WQI with SHAP on Irish coastal observations | Highlights that index definitions determine the prediction task. Its regression results cannot be compared directly with this project's classes. |
| Lundberg and Lee (2017), NeurIPS [6] | Additive SHAP feature attribution | Provides the basis for checking that the baseline plus local contributions reconstruct the selected model output. |

This focused review motivates explicit index definitions, preprocessing checks, and visible model explanations. It is not a registered systematic review. The project's practical gap is showing model evidence and independent parameter-rule evidence together, especially when they disagree.

## Target definition

Project labels are generated by [`src/data/compute_wqi.py`](src/data/compute_wqi.py). For available parameters (A), the weighted arithmetic implementation computes:

\[
WQI = \frac{\sum_{i \in A} q_i/S_i}{\sum_{i \in A} 1/S_i}
\]

Here (q_i) is a parameter sub-index and (S_i) is its configured standard. Weights are renormalised when parameters are unavailable. The executable code permits at least three active parameters and can score up to 13. **The written standard describes a different minimum-parameter requirement.** Resolve this inconsistency before changing labels or retraining.

| Project WQI score | Project class |
|---:|---|
| 0–25 | Excellent |
| >25–50 | Good |
| >50–75 | Poor |
| >75–100 | Very Poor |
| >100 | Unsuitable |

These project classes should not be treated as interchangeable with regulatory designated-use classes or MPCB's modified NSF index. See [`Docs/wqi_standard.md`](Docs/wqi_standard.md).

## Preprocessing and exploratory analysis

The data workflow performs exact-timestamp joins, schema validation, missingness review, feature selection, target generation, stratified splitting, and training-fitted preprocessing. Sparse fields are not added to the frozen model solely because they exist in source files.

The training split is stratified 80:20 with seed 42. Median imputation and standard scaling are fit on training data and saved in the inference pipeline. The pipeline derives log10 FC using a lower bound of 1. WQI score, labels, and station, location, and time fields are excluded from model predictors.

| Target class | Count | Share |
|---|---:|---:|
| Excellent | 7 | 0.21% |
| Good | 110 | 3.35% |
| Poor | 455 | 13.84% |
| Very Poor | 919 | 27.96% |
| Unsuitable | 1,796 | 54.64% |

EDA notebooks are in [`notebooks/`](notebooks/), the summary is [`reports/eda_summary.md`](reports/eda_summary.md), and figures are in [`reports/figures/`](reports/figures/).

## Models and evaluation

The baseline comparison includes Logistic Regression, Decision Tree, Random Forest, and XGBoost, with tuned tree and forest experiments also recorded. Macro-F1 was declared as the primary selection metric because it weights each class equally. Accuracy, weighted F1, and severe-class recall provide complementary views.

The saved evaluation selected the class-weighted Decision Tree by macro-F1. Re-running inference on the saved 658-record holdout produced:

| Metric | Result |
|---|---:|
| Accuracy | 0.9377 |
| Macro-F1 | 0.9067 |
| Weighted F1 | 0.9375 |
| Correct predictions | 617 / 658 |

| Class | Precision | Recall | F1 | Holdout support |
|---|---:|---:|---:|---:|
| Excellent | 1.000 | 1.000 | 1.000 | 1 |
| Good | 0.800 | 0.727 | 0.762 | 22 |
| Poor | 0.863 | 0.901 | 0.882 | 91 |
| Very Poor | 0.928 | 0.908 | 0.918 | 184 |
| Unsuitable | 0.970 | 0.975 | 0.972 | 360 |

The Excellent score is based on one holdout record, so it is not a reliable estimate for that class. For the saved split, the baseline tree macro-F1 of 0.9067 was above its SMOTE result of 0.9007 and random-oversampling result of 0.9015. These comparisons do not prove general superiority across samples or locations.

![Accuracy and macro-F1 comparison](reports/manuscript/comparison_v2.png)

![Decision Tree holdout confusion matrix](reports/manuscript/confusion.png)

The model's “100% probability” means all training observations in the selected decision-tree leaf shared its class. It does not mean 100% accuracy or guarantee the unseen sample's true condition. Holdout metrics describe only that saved split.

## Results and limitations

The saved comparison shows XGBoost with the highest listed accuracy and the selected Decision Tree with the highest macro-F1. The confusion matrix records errors between adjacent classes, including Good classified as Poor and some Very Poor or Unsuitable observations assigned a less severe class. These results support screening and investigation, with review of source measurements and context.

The Krishna River case illustrates differences between index definitions. MPCB station 37 at Maighat, Sangli, lists a February 2026 observation with pH 7.8, DO 6.3 mg/L, BOD 2.6 mg/L, and FC 4 MPN/100 mL. MPCB reports WQI 87.10 as Good to Excellent under its modified NSF method. The project model predicts Very Poor with a leaf probability of 100%, while all four submitted measurements pass configured individual rules.

Applying the project formula to those four measurements gives WQI 80.09624, within the project's Very Poor band. MPCB uses different sub-indices, score direction, and class boundaries, including DO as percent saturation. The reported values and classes are not directly interchangeable. The exact external score cannot be independently recomputed without dissolved-oxygen saturation details. Full audit: [`Docs/assessment_disagreement.md`](Docs/assessment_disagreement.md).

Other limitations:

- The classifier learns labels generated by the project's WQI code, not independently adjudicated regulatory outcomes.
- The written and executable minimum-parameter requirements differ.
- A random stratified observation split does not establish performance on unseen stations, basins, or years.
- Decision-tree leaf probabilities have not been calibrated.
- Parameter rules cover configured measurements and do not establish compliance for every water use.
- Local warmed-server timings do not establish public deployment or concurrent-load performance.
- The current environment reports a scikit-learn artifact/runtime version warning.

## System architecture

![Assessment flow architecture](reports/manuscript/architecture_v2.png)

The React + Vite frontend calls the local Python HTTP API. The backend validates raw measurements, runs the frozen model pipeline, computes class-specific SHAP, and evaluates configured parameter rules. The dashboard presents Overview, Water Quality Assessment, Prediction and Explainability, Parameter Analysis, Decision Support, Model Evaluation, and Historical Trends. Decision Support exposes prediction, model evidence, parameter interpretation, and recommended actions. It is an exploratory interface, not an automated regulator.

## Run the dashboard

Requirements: Python 3.10–3.12 and Node.js 22.12 or later. The tracked model supports sample predictions without the raw CSVs. Historical Overview and Trends require the labeled CPCB dataset, which is not in Git.

Open two PowerShell terminals.

Terminal 1, from the repository root:

```powershell
.\venv\Scripts\python.exe -m app.api
```

Terminal 2:

```powershell
cd app\frontend
npm.cmd ci
npm.cmd run dev
```

Open the local URL printed by Vite, usually `http://localhost:5173`. Vite proxies API requests to `http://127.0.0.1:18741`. Stop either process with Ctrl+C.

## Test and build

Run Python tests from the repository root with the project environment active:

```bash
python -m pytest -q
```

The recorded full local run passed 245 tests with the official data available. GitHub Actions runs the standard suite with deterministic generated fixtures and excludes tests that assert properties of the six original CPCB files. Coverage details are in [`reports/test_summary.md`](reports/test_summary.md).

Build and test the frontend:

```powershell
cd app\frontend
npm.cmd run build
npm.cmd test -- --workers=1
```

Playwright uses installed Microsoft Edge on Windows and starts local API and Vite servers.

## Repository guide

```text
app/                   API, input, prediction, and dashboard history
app/frontend/          React + Vite interface and Playwright tests
config/                Project data and parameter-rule configuration
data/                  Source acquisition notes; bulk data excluded from Git
Docs/                  Data, WQI, model, interface, and audit documentation
models/                Frozen best_model.pkl artifact
notebooks/             EDA and SHAP analyses
reports/               Metrics, figures, and test evidence
src/data/              Joining, preprocessing, and WQI target generation
src/models/            Training, evaluation, and prediction
src/explainability/    SHAP implementation
src/decision_support/  Rule engine and recommendations
tests/                 Python unit and integration tests
```

## Data access and code

Source code and the MIT license are in this repository: [Water Quality Monitoring on GitHub](https://github.com/ajstarks117/Water-Quality-Monitoring). Raw CPCB CSVs and interim datasets are excluded from version control. Do not commit dataset files, credentials, local environment files, or local artifacts. Obtain source data through the portal and supplying agency, and verify reuse terms before redistribution. No public archive of the six CSV files is provided.

## References

[1] H. A. Madni et al., “Water-Quality Prediction Based on H2O AutoML and Explainable AI Techniques,” *Water*, vol. 15, no. 3, art. 475, 2023. [doi:10.3390/w15030475](https://doi.org/10.3390/w15030475).

[2] N. G. Rezk, S. Alshathri, A. Sayed, and E. E.-D. Hemdan, “EWAIS: An Ensemble Learning and Explainable AI Approach for Water Quality Classification Toward IoT-Enabled Systems,” *Processes*, vol. 12, no. 12, art. 2771, 2024. [doi:10.3390/pr12122771](https://doi.org/10.3390/pr12122771).

[3] M. K. Nallakaruppan et al., “Reliable water quality prediction and parametric analysis using explainable AI models,” *Scientific Reports*, vol. 14, art. 7520, 2024. [doi:10.1038/s41598-024-56775-y](https://doi.org/10.1038/s41598-024-56775-y).

[4] P. Liu, J. Wang, A. K. Sangaiah, Y. Xie, and X. Yin, “Analysis and Prediction of Water Quality Using LSTM Deep Neural Networks in IoT Environment,” *Sustainability*, vol. 11, no. 7, art. 2058, 2019. [doi:10.3390/su11072058](https://doi.org/10.3390/su11072058).

[5] A. Kandel and R. Shakya, “Comparative Analysis of Traditional and Ensemble Models for Water Quality Index Prediction with Explainable AI,” *International Journal on Engineering Technology*, vol. 3, no. 1, pp. 91–99, 2025. [doi:10.3126/injet.v3i1.87014](https://doi.org/10.3126/injet.v3i1.87014).

[6] S. M. Lundberg and S.-I. Lee, “A Unified Approach to Interpreting Model Predictions,” *Advances in Neural Information Processing Systems*, vol. 30, 2017. [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html).

## Supporting project records

- [Dataset and join decisions](Docs/dataset_decision.md)
- [Data dictionary](Docs/data_dictionary.md)
- [Cleaning decisions](Docs/cleaning_decisions.md)
- [WQI standard and target details](Docs/wqi_standard.md)
- [Model selection criterion](Docs/model_selection_criterion.md)
- [EDA summary](reports/eda_summary.md)
- [Test summary](reports/test_summary.md)
- [Edge-case results](Docs/edge_case_results.md)
- [Security checklist](Docs/security_checklist.md)
- [Assessment disagreement audit](Docs/assessment_disagreement.md)
- [Performance summary](reports/performance_summary.md)
