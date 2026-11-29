# Predicting Single vs Multi-Planet Systems from Host Star Characteristics
**Student Name:** Eunan Ó Gallachóir  
**Student ID:** 23437944  
**Email:** e.ogallachoir1@universityofgalway.ie  
**Project Repository:** https://github.com/eunangallagher/exoplanet_system_classifier

---

## 1. Problem Framing & Summary Recommendation
This project investigates the possibility of using machine learning models to predict if a host star supports a single-planet or multi-planet system using only the star's physical characteristics. Understanding whether certain stellar traits such as mass, temperature, radius, surface gravity, metallicity and companion star count correlate with multi-planet formation can help astronomers prioritise which newly discovered stars deserve an expensive, long-term telescope follow-up observation.

To test this, 6 models were evaluated on a cleaned dataset of 3,343 unique planetary systems from the NASA Exoplanet Archive. The 6 models are a majority-class Dummy baseline, a Decision Tree, a Random Forest, an unbalanced Neural Network (MLP v1), an oversampled Network (MLP v2) and a HistGradientBoosting classifier. Because 82.36% of the systems in the dataset are single-planet systems, the dummy baseline achieves 82.36% overall accuracy while failing to detect any multi-planet systems (0.00 recall).

After designing the preprocessing to account for the class imbalance, HistGradientBoosting achieved the strongest overall balance among the working models, reaching 61.58% overall accuracy and producing the fewest false alarms (194 false positives). The second best model was the Balanced Neural Network (MLP v2) which reached   60.84% accuracy and 0.50 Recall. Because of the noisy labels introduced by observational telescope bias the multi-planet precision is stuck around 0.20-0.23. This means that these models are not suitable for fully automated classification. Instead, I recommend deploying HistGradientBoosting as a pilot, human-in-the-loop screening tool in batch mode to rank cadidate stars for review by astrophysicists.


## 2. Dataset & Exploratory Data Audit
The data for this investigation came from the Planetary Systems Composite Parameters (PSCompPars) table in the NASA Exoplanet Archive. Which is maintained by the NASA Exoplanet Science Institute at Caltech (Christiansen et al., 2025). The archive is in the public domain and specifically allows academic and research use. Because the archive stores all the published parameter sets, the table was downloaded using default_flag = 1 to keep only NASA's standard composite values. This gave us an initial raw table of 6,451 rows and 10 columns.

To predict the system size from the host star alone, six physical stellar features were selected. Number of stars in the system (sy_snum), effective temperature (st_teff), stellar radius (st_rad), stellar mass (st_mass), metallicity (st_met), and surface gravity (st_logg). All error/uncertainty columns were left out to keep the feature space clean. Because the table lists one row per confirmed planet rather than per star, rows were grouped by unique host star (hostname) to combine  multi planet systems into single rows and eliminate duplicate star entries. Using the planet count column (sy_pnum), a binary target variable was created where 0 represents a single planet system (sy_pnum < 2) and 1 represents a multi-planet system (sy_pnum >= 2)

The initial audit showed a lot of missing data across several stellar measurements. Metallicity had the most missing values (2,009), then surface gravity (1,136), mass (877), radius (841) and effective temperature (773). While the number of stars per system (sy_snum) and the number of planets per system (sy_pnum) had no missing entries. After dropping all records with missing values in any of the six features, we were left with a table of 3,343 complete, unique host star systems with no impossible physical outliers. Then after examining the target distribution a strong class imbalance was found, 82.42% of the cleaned systems (2,204 in the training set) are labelled as single-planet systems (0), whereas only  17.58% (470 in the training set) are multi-planet systems (1).


## 3. Preprocessing Pipeline & Evaluation Design

To make sure this work is reproducible without any data leakage, the raw dataset was cleaned and split in a strict sequence before any model training took place. Firstly the rows were grouped by host star (hostname) and filtered using .dropna() so that only rows with complete stellar entries remained. After the input matrix (X) and binary target (y) were separated, the dataset of 3,343 systems was divided using an 80/20 train/test split (2,674 training systems and 669 testing systems) with a fixed random_state=42 so that the work is reproducible.

Importantly, stratification (stratify = y) was used during the split so that both the training and test sets preserved the exact 82.4% to 17.6% class ratio. Keeping the 20% test set completely isolated from the start ensures no data leakage. Then, all subsequent transformations, like feature scaling (StandardScaler) and minority-class over-sampling (sklearn.utils.resample) for the neural network, were fitted strictly on the training set before being applied to the test set.

Because most of the systems in the dataset are single-planet systems, using raw overall accuracy is misleading. A model that blindly guesses Class 0 every time achieves 82.36% accuracy even though it is useless at discovering multi-planet systems. Instead, the models were compared using five complementary metrics on the isolated test set. Overall Accuracy, Balanced Accuracy (which weights both classes equally), and Precision, Recall and F1-score specifically for the minority class (1). Also, a 2x2 confusion matrix was used to track true positives against false alarms.

## 4. Modelling & Hyperparameter Tuning

Six models which came from four distinct model families were trained and evaluated under the exact same protocol to ensure a fair comparison:

* **Dummy Classifier (Baseline):** This model uses strategy="most_frequent" to always predict Class 0 (single-planet system). This establishes the minimum performance floor that any learned model must beat.

* **Decision Tree Classifier:** Chosen as a simple, interpretable white box model. It was tuned with max_depth=5 to prevent overfitting to noise. It was also tuned class_weight="balanced" so that errors on the minority multi-planet class were penalised more heavily.

* **Random Forest Classifier:** This model was selected as a bagging ensemble (n_estimators=100) to reduce the high variance of a single decision tree. It was tuned using max_depth=8 and class_weight="balanced" to improve generalisation while still penalising errors on the multi-planet class more heavily.

* **Raw Neural Network (MLP v1):** A multi-layer perceptron (hidden_layer_sizes=(64, 32), max_iter=500) wrapped inside a StandardScaler pipeline so large temperature values (st_teff) would not overpower smaller values like metallicity (st_met). Because MLPClassifier lacks a class_weight parameter, this version was trained on the raw unbalanced dataset to test how well a neural network works when one class is in a strong majority.

* **Balanced Neural Network (MLP v2):** To fix the problem where the unbalanced neural network (MLP v1)chose almost exclusively the majority-class, random oversampling (sklearn.utils.resample) was applied strictly to the training split (X_train) to create a 50/50 balanced training set. Then this model was tuned to a simpler network (hidden_layer_sizes=(32,16)) with L2 regularisation (alpha=0.1) to prevent overfitting on the duplicated minority rows.

* **HistGradientBoostingClassifier:** Chosen as a boosting ensemble (max_iter=100, learning_rate=0.05) that builds shallow trees (max_depth=4) sequentially to correct previous errors. It was tuned using class_weight=balanced so that the class imbalance is handled without oversampling.

## 5. Results, Visualisations & Error Analysis


| Model | Overall Accuracy | Balanced Accuracy | Precision (Multi) | Recall (Multi) | F1-Score (Multi) | False Positives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dummy Classifier (Baseline)** | 82.36% | 50.00% | 0.00 | 0.00 | 0.00 | 0 |
| **Decision Tree Classifier** | 49.33% | 58.58% | 0.22 | 0.73 | 0.34 | 307 |
| **Random Forest Classifier** | 59.34% | 57.00% | 0.23 | 0.53 | 0.32 | 217 |
| **Raw Neural Net (MLP v1)** | 81.91% | 49.73% | 0.00 | 0.00 | 0.00 | 3 |
| **Balanced Neural Net (MLP v2)** | 60.84% | 56.58% | 0.23 | 0.50 | 0.31 | 203 |
| **HistGradientBoosting** | 61.58% | 55.70% | 0.22 | 0.47 | 0.30 | 194 |

![Model Performance Comparison](model_comparison.png)


![Stellar Feature Importance](feature_importance.png)

**Visualisation Insights:**
As shown in model_comparison.png, both the Dummy Classifier and Raw Neural Net (MLP v1) were unable to identify a single multi-planet system (0.00 Precision, Recall and F1-score). Once the class imbalance was addressed, all four tuned models did better than the      50.00% balanced accuracy floor. In the Random Forest feature importance chart (feature_importance.png), Effective Temperature (st_teff ~0.24) and surface Gravity (st_logg ~0.22) contributed most to predictions. These were followed by radius (~0.19), mass (~0.18) and metallicity (~0.15). Number of Stars had almost no predictive influence (~0.015).

**Error Analysis and Model Trade-Offs:**
The 2x2 confusion matrices clearly show a trade-off between catching multi-planet systems and avoiding false alarms.
* **Majority-Class Collapse (MLP v1):** Without oversampling to correct the imbalance, MLP v1 predicted class 1 only three times and got all three wrong (0 True Positives, 3 False Positives, 118 False Negatives). Because of this the raw MLP did worse than the Dummy Classifier.
* **Over-Prediction in Simple Trees:** With class_weight=balanced, the Decision Tree caught 86 out of 118 true multi-planet systems (0.73 Recall). But it falsely predicted 307 single-planet systems as multi-planet systems, which pulled its overall accuracy down to 49.33%.
* **Best Error Balance:** HistGradientBoosting and the balanced Neural Network (MLP v2) lowered false alarms down to 194 and 203 respectively while still catching around half of the true multi-planet systems (55 and 59 True Positives). Interestingly, Random Forest, MLP v2 and HistGradientBoosting all plateaued around 59-63% accuracy and 0.22-0.23 precision. This indicates that there may be an underlying limit in the data rather than bad model choices.


## 6. Responsible ML, Limitations & Deployment Outlook

Even though the NASA Exoplanet Archive has no personal or sensitive human data in it, deploying an astrophysical classifier still carries risks around interpretability, label noise and wasted research resources.

* **Observational Selection Bias and Noisy Labels:** The biggest limitation of this dataset is that it is not a true random sample of nearby stars. The methods scientists currently use to detect planets, such as transit photometry and radial velocity, are strongly biased towards discovering large planets that orbit close to bright stars. Because of this many of the stars labelled as single-planet (0) in the archive  almost definitely  host smaller or wider orbiting planets that current telescopes have not yet detected. This noise that is inherent to this dataset explains why 4 different model families hit an accuracy ceiling of around 60-62% using only host star properties.

* **Operational Risks and Interpretability:** The best performing models also hit a multi-planet precision ceiling of ~0.22-0.23. This means that around three out of every four systems that were predicted to be multi-planet  by the models are false positives. Relying on these predictions alone would waste expensive telescope observation time. Also, black box models like MLP v2 lack the transparency that is inherent to tree based ensembles, which makes it much harder for astronomers to verify why a star was predicted to be the host of a multi-planet system.

* **Recommended Deployment and Drift Monitoring:** Because these predictions are probabilistic rather than definitive, I recommend deploying HistGradientBoosting as a pilot, human-in-the-loop screening tool running in batch mode on newly catalogued stars. Instead of letting the model make automated decisions, the model should rank candidate stars for astrophysicists to review with light-curve data. In the future, as new missions (such as PLATO or the Nancy Grace Roman Space Telescope) detect smaller, wider orbiting planets, the dataset will change. Which will alter the relationship between host star characteristics and planet counts. This means the model will need to be retrained and recalibrated periodically.

## 7. Conclusion & Reflective Changelog

This project showed that machine learning models can find real predictive signals from host star properties to identify multi-planet systems. They mostly outperformed the naive majority class baseline across balanced accuracy and F1-score. Out of the six models tested, HistGradientBoosting (61.58% overall accuracy, 194 false positives) and Balanced Neural Network (MLP v2) (60.84% overall accuracy, 0.50 recall, 0.31 F1-score) reached the best overall balance, while the Random Forest (59.34% accuracy, 0.32 F1-score) reached comparable performance with clear feature interpretability. However, because of the noisy single-planet labels produced by telescope selection bias, multi-planet precision is kept to around 0.22-0.23. This means that these models should only be used as a pilot, human-in-the-lositive-Unlabeled learning or unsupervised clustering to find unconfirmed multi-planet candidates hidden inside the single-planet class. Also, i would recommend tuning probability thresholds to reduce the amount of false alarms.

**Reflective Changelog:**
* **DataSet Filtering (default_flag=1 and Grouping by Star):** The first time I downloaded the dataset it contained over 40,000 duplicate rows. Then, after Filtering by NASA's default parameter flag and grouping by hostname the dataset was condensed into 3,343 unique solar systems. This also prevented duplicate-star leakage between training and test splits.
* **Addressing Class Imbalance(class_weight="balanced):** The initial baseline test showed that raw accuracy (82.36%) hid a complete failure to detect multi-planet systems (0.00 recall). Then, after adding balanced class weights, the tree models were forced to learn the minority class boundaries.
* **Rescuing the Neural Network(MLP v1 to MLP v2):** Because there is no built in class weight parameter in MLPClassifier, MLP v1 just guessed single-planet (0)for all but 3 of the test set, and got those three incorrect(0.00 recall). After applying random over-sampling strictly to X_train and adding L2 regularisation (alpha=0.1) to MLP v2, the multi-planet recall jumped from 0.00 to 0.50 without leaking test data. 

## 8. Assistance Declaration
I used GitHub Copilot in VS Code to help structure the scikit-learn evaluation metrics, oversampling pipeline and matplotlib plotting syntax. All code was run, verified, and interpreted by me locally.
