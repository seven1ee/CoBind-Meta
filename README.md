
# CoBind-Meta

**CoBind-Meta: Co-learning Drug–Target Affinity and Interactions for Few-Shot Prediction**

## Abstract

Predicting drug–target relationships for novel targets remains challenging owing to limited experimental data and the difficulty of integrating heterogeneous supervisory signals. Here we present CoBind-Meta, a few-shot meta-learning framework that jointly models drug–target affinity (DTA) regression and drug–target interaction (DTI) classification. A shared-representation dual-task prediction network integrates complementary supervision, while cross-task transfer-guided adaptive selection (CTAS) dynamically prioritizes training tasks according to adaptation gains and cross-task feedback. Scale-direction gradient harmonization (SDGH) further coordinates joint optimization by balancing gradient magnitudes and mitigating directional conflicts. Experiments on KIBA and BindingDB show approximately 2–3% relative improvements in key metrics across DTA and DTI metrics, with ablation studies supporting the contributions of both modules. CoBind-Meta thus provides a unified strategy for few-shot drug–target prediction with potential applications in early-stage drug discovery.

## Keywords

Meta-learning · Drug–target prediction · Adaptive task selection · Multi-task optimization · Few-shot learning

## Data Availability

The datasets used in this study are publicly available from the following sources:

- **LIT-PCBA:** https://drugdesign.unistra.fr/LIT-PCBA/
- **VSDS-VD:** https://doi.org/10.5281/zenodo.14874127
- **DrugBank:** https://go.drugbank.com/
