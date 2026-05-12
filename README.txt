# Adaptive Sequential Virtual Ablation

A synthetic adaptive systems project for studying sequential virtual ablation, hidden-state re-estimation, and post-lesion adaptation in a simplified atrial fibrillation (AF)-inspired local model.

## Project overview

This repository contains a small-scale computational framework developed for an Adaptive Systems course. The project does not aim to claim clinically valid ablation targets. Instead, it demonstrates the logic of an adaptive sequential intervention pipeline in a simplified AF-inspired setting.

The workflow of the project is:

1. generate a synthetic nonlinear regional dataset,
2. build baseline visualisations and classifiers,
3. estimate a hidden abnormal state using a state-space model,
4. apply a virtual lesion to a selected region,
5. adaptively re-estimate the hidden state after intervention,
6. update uncertainty after lesion,
7. choose the next intervention target from the updated system rather than from the original static ranking.

## Main contribution

The main contribution of this project is not simple lesion ranking. The main contribution is the implementation of an adaptive sequential estimation-and-intervention loop in which each lesion changes the hidden system, and the estimator must adapt before the next decision is made.

This means that the project focuses on:

- hidden-state estimation,
- post-lesion re-identification,
- online uncertainty updating,
- adaptive sequential decision-making.

## Repository structure

```text
adaptive-sequential-virtual-ablation/
│
├── AdaptiveKalmanModelV2.py
├── DataSet.py
├── LabelVisualization.py
├── LesionOperatorV2.py
├── LogisticRegressionModel.py
├── RandomForest.py
├── RunAdaptiveLesionOperatorV2.py
├── RunAllVisualizations.py
├── RunSequentialGreedyAblationV2.py
├── RunStateSpaceModel.py
├── SequentialGreedyAblationV2.py
├── StateSpaceModel.py
├── Visualization.py
│
├── legacy/
│   └── older development versions
│
├── results/
│   └── generated figures and outputs
│
├── requirements.txt
├── .gitignore
└── README.md


Main files
Core model files:
DataSet.py
Generates the synthetic AF-inspired dataset and regional features.
StateSpaceModel.py
Defines the hidden-state and observation framework.
AdaptiveKalmanModelV2.py
Implements the adaptive recursive estimator.
LesionOperatorV2.py
Applies virtual lesion effects to the hidden regional model.
SequentialGreedyAblationV2.py
Implements sequential greedy candidate testing and lesion selection.
Run scripts
RunAllVisualizations.py
Generates baseline plots and visual inspection of the dataset.
RunStateSpaceModel.py
Runs the initial state-space model before intervention.
RunAdaptiveLesionOperatorV2.py
Runs single-step adaptive lesion analysis.
RunSequentialGreedyAblationV2.py
Runs the sequential adaptive ablation pipeline.
Baseline models
LogisticRegressionModel.py
RandomForest.py

These baseline models were included to confirm that the synthetic feature space contains meaningful structure before moving to recursive adaptive estimation.


Installation

Install the required Python packages with:
pip install -r requirements.txt

How to run

Run the project in this order:

1. Visualisation and baseline
python RunAllVisualizations.py

2. Initial state-space model
python RunStateSpaceModel.py

3. Single-step adaptive lesion analysis
python RunAdaptiveLesionOperatorV2.py

4. Sequential adaptive ablation
python RunSequentialGreedyAblationV2.py

Interpretation

This is a synthetic and simplified local model. It should not be interpreted as a validated clinical digital twin or a patient-specific ablation tool.

The project is best understood as a methodological demonstration of how an adaptive system can:

estimate hidden system state from observations,
intervene on the system,
update uncertainty after intervention,
and revise the next decision using the updated post-lesion state.
Limitations
synthetic local model,
not patient-specific,
simplified AF-inspired dynamics,
simplified coupling assumptions,
not a validated clinical ablation framework,
hidden burden is a surrogate disorder metric.
Future work

Future extensions may include:

comparison between fixed and adaptive covariance filters,
larger spatial models,
more realistic global atrial geometry,
richer physiological coupling,
real electrogram data integration,
more advanced disorder metrics.

Author:
Sara Yasinian
