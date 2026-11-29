# Exoplanet System Classifier

CT4101 Machine Learning Portfolio Project  
Student: Eunan Ó Gallachóir (23437944)  

This project investigates whether machine learning models can predict if a multi-planet or single-planet system orbits a star using only the host star's physical properties (`sy_snum`, `st_teff`, `st_rad`, `st_mass`, `st_met`, and `st_logg`).

## Headline Findings
* **Best Overall Model:** HistGradientBoosting achieved the highest overall accuracy (61.58%) and lowest false-positive count (194) among the tuned models, closely followed by the Balanced Neural Network (MLP v2) (60.84% accuracy, 0.50 recall).
* **Recommendation:** Recommended as a pilot, human-in-the-loop batch screening tool to prioritise candidate stars for telescope follow-up, rather than an automated classifier.

## Dataset Source
* **Table:** Planetary Systems Composite Parameters (`PSCompPars`) from the NASA Exoplanet Archive (Caltech, public domain / academic use).
* **File:** `exoplanet_archive_dataset.csv` (pre-filtered using `default_flag=1`).

## Environment & Requirements
* **Python Version:** Python 3.13
* **Required Packages:** Listed in `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `matplotlib`).

## How to Set Up and Run the Project
1. Clone or download this repository to your machine.
2. Open a terminal in the root directory of this folder (`exoplanet_system_classifier`).
3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the full pipeline to evaluate all six models and generate the comparison charts (`model_comparison.png` and `feature_importance.png`):
   ```bash
   python main.py
   ```

## Key Files
* `main.py`: Runs all six classifiers under the same evaluation protocol and saves the visualisations.
* `preprocessing.py`: Cleans the raw CSV, groups planets by host star (`hostname`), and creates the 80/20 stratified train/test split.
* `dummy_classifier.py`, `decision_tree_classifier.py`, `random_forest_classifier.py`, `neural_network_classifier.py`, `nn_classifier_v2.py`, `gradient_boost_classifier.py`: Individual model scripts.
* `utils.py`: Reusable Matplotlib plotting functions.
* `Final_Report_23437944.pdf`: Complete project report (problem framing, audit, methodology, results, limitations, and assistance declaration).
