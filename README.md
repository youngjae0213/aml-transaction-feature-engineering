# Anti-Money Laundering Detection Using Machine Learning and Feature Engineering

**Can the same Random Forest catch more laundering transactions while flagging fewer legitimate ones?** On IBM's synthetic HI-Small test set, adding 20 transaction and account-history features to the original 40 inputs increased detections from **372 to 783** and reduced false alerts from **1,687 to 692**. Both runs used an unweighted Random Forest with a decision threshold chosen separately on validation data.

This repository documents Youngjae Lee's feature-engineering experiment for *Data Science for Mechanical Systems*. The 40-feature reference results are credited to [Jerry's baseline](https://github.com/jerry-lbz/AML-Transaction-Detection); the notebook trains the 60-feature models and compares them with Jerry's reported metrics. It does not retrain the 40-feature models.

## 1. Data and evaluation design

Source: [IBM Transactions for Anti-Money Laundering, Kaggle](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml). Only **HI-Small_Trans.csv** is needed. The target is the transaction-level label `Is Laundering`. After removing nine exact duplicates, transactions were split chronologically, keeping equal timestamps together.

| Split | Transactions | Laundering | Purpose |
|---|---:|---:|---|
| Train | 3,554,647 | 2,856 | Fit encoder and forests |
| Validation | 761,590 | 760 | Choose thresholds and compare configurations by F1 |
| Test | 762,099 | 1,561 | Evaluate with thresholds fixed |

## 2. What changed?

The original inputs were payment and received amounts, hour, and one-hot encoded currencies and payment format (**40 columns**). The experiment adds **20 columns**:

| Added inputs | Count | Examples |
|---|---:|---|
| Sender and receiver activity | 8 | Number of transactions in the last hour/day, distinct counterparties in 24 hours, time since the preceding transaction |
| Sender and receiver amount history | 6 | Prior 24-hour total, historical mean, current amount divided by the historical mean, computed within currency |
| Transaction and account relationships | 5 | Same bank, self-transfer, cross-currency, first observed transfer to this recipient, prior 24-hour pair count |
| Calendar | 1 | Day of week |

For example, a $10,000 payment means something different for a sender whose previous payments averaged $100 than for one whose average was $10,000. The amount ratio lets the forest distinguish them. **History uses strictly earlier timestamps**: transactions sharing a timestamp cannot contribute to one another's history. Account IDs are used to construct features, not as model inputs. The notebook includes small, hand-checkable tests of the history functions.

## 3. Model selection

Two forests (50 trees, max depth 15, seed 42) were fitted: one unweighted and one with balanced class weights. Each was evaluated at its default cutoff and at the cutoff maximizing validation F1. These are **four decision rules, not four separately trained forests**.

| 60-feature configuration | Threshold | Validation F1 | Test precision | Test recall | Test F1 |
|---|---:|---:|---:|---:|---:|
| Unweighted, default | 0.5000 | 0.3224 | 94.7% | 29.5% | 0.4502 |
| **Unweighted, tuned** | **0.1927** | **0.5147** | **53.1%** | **50.2%** | **0.5158** |
| Balanced, default | 0.5000 | 0.1092 | 11.7% | 85.8% | 0.2066 |
| Balanced, tuned | 0.9030 | 0.3304 | 55.0% | 37.9% | 0.4484 |

The **unweighted, tuned** forest was selected by validation F1. The balanced forest at its default cutoff had higher test recall, but generated 10,072 false alerts. The appropriate operating point depends on the cost of investigating alerts versus missing laundering.

![Validation F1 by forest configuration, original versus engineered inputs](figures/validation_F1_score.png)

## 4. Did the new features help?

Same model recipe, same test period, same threshold-selection rule:

| Test metric: unweighted forest, tuned cutoff | Original 40 | Engineered 60 |
|---|---:|---:|
| Average precision (AP) | 0.1173 | **0.5153** |
| Precision | 18.1% | **53.1%** |
| Recall | 23.8% | **50.2%** |
| F1 | 0.2055 | **0.5158** |
| Laundering detected | 372 | **783** |
| False alerts | 1,687 | **692** |
| Total alerts to review | 2,059 | **1,475** |

The improvement was not just a different cutoff: **AP also increased**, indicating a better overall ranking of suspicious transactions. The PR plot below compares the **two 60-feature forests**, not 40 vs. 60. Changing a cutoff changes a point on the curve, not the curve itself.

![Test precision–recall curves for the two engineered-feature forests](figures/PR_Curve_Test.png)

The unweighted forest's top three impurity-based importances were time since the sender's last transaction, current-to-historical sender amount ratio, and sender historical mean amount. These rankings describe how the forest split the data; they do not establish causation or isolate the gain from any one feature.

![Highest-ranked features in the unweighted 60-feature random forest](figures/Baseline_RF_importance.png)

**Limitations.** The selected rule still missed 778 of 1,561 laundering transactions. This is one chronological test period on synthetic data; neither real-world effectiveness nor investigation costs were measured.

## 5. Reproduce or explore

1. Download and extract `HI-Small_Trans.csv` from Kaggle. No accounts file, patterns file, shared Drive ID, or trained model is required.
2. Open [the notebook](notebooks/aml_feature_engineering.ipynb) in Google Colab. Upload the CSV to the runtime at `/content/HI-Small_Trans.csv` or change `DATA_PATH` in the dataset cell. The recorded run used scikit-learn 1.6.1.
3. Run cells in order. They check split counts, construct historical features, train both forests, tune thresholds on validation, and evaluate on test. The final cell downloads a results archive. The two training steps alone took about 31 minutes combined in the recorded run; hardware and preprocessing add variability.
4. To inspect the completed run without training, open the files below. Results for 40 features in the comparison tables come from Jerry's reported results; the standalone 60-feature CSVs are the outputs of this notebook.

| Artifact | What to look for |
|---|---|
| [Final comparison](results/final_comparison.csv) | All eight feature-set / decision-rule combinations on test |
| [Validation comparison](results/validation_comparison.csv) | Evidence used to choose the decision rule |
| [Test comparison](results/test_comparison.csv) | Precision, recall, false alerts and changes from the reference |
| [Feature importance](results/feature_importance.csv) | Full rankings for both trained forests |
| [All figures](figures/) · [All tables](results/) | Original exported PNGs and CSVs, including thresholds, split sizes and training times |
