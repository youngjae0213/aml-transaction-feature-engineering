# Anti-Money Laundering Detection Using Machine Learning and Feature Engineering

**On the same chronological Test Set, Threshold RF detected 783 laundering transactions instead of 372 while reducing false alerts from 1,687 to 692.** The difference was the information available to the classifier: the 60-feature experiment added account activity, amount history and transaction relationships to the 40 Original Features. Both experiments chose their own Decision Threshold on the Validation Set.

[Feature definitions](#7-feature-engineering) · [Test results](#13-final-test-results) · [Final model selection](#16-final-model-selection) · [Reproduce the experiment](#21-repository-structure-and-reproduction)

## 1. Project overview

Anti-money laundering (AML) includes identifying transactions that warrant investigation. Here the task is narrower: predict the transaction-level laundering label in the synthetic IBM HI-Small dataset. A false positive sends a normal transaction for review; a false negative leaves a labeled laundering transaction unflagged. A model can achieve over 99% accuracy by flagging nothing, so this project evaluates both detections and the alerts required to find them.

An isolated payment describes what happened, but not whether it was unusual for either account. This study tests whether 20 Engineered Features describing that context improve the precision–recall trade-off without changing the classifier family.

## 2. Research questions and objectives

1. With the Random Forest recipe held as close as possible to the reference, does adding account history improve the **ranking** of laundering transactions?
2. At a Decision Threshold chosen by validation F1-score, can the classifier detect more laundering **and** raise fewer false alerts?
3. Does Class Weighting still help once transaction history is available? Which of the four configurations best balances precision and recall under the chosen criterion?

## 3. Dataset

[IBM Transactions for Anti-Money Laundering](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) contains synthetic financial transactions. We use **HI-Small_Trans.csv** to match the reference population and derive account histories from the same event stream. No account metadata, pattern annotations or other dataset variants are used.

The **raw** file contains **5,078,345 transactions**: 5,073,168 normal and 5,177 labeled laundering (**0.101943%**). Its 11 columns are ten input variables and one target; they are not eleven model features.

| Raw column | Meaning / role |
|---|---|
| Timestamp | Transaction time |
| From Bank | Sending bank identifier |
| Account (first occurrence) | Sending account at that bank |
| To Bank | Receiving bank identifier |
| Account (second occurrence; read as `Account.1`) | Receiving account at that bank |
| Amount Received | Amount credited, in the receiving currency |
| Receiving Currency | Currency of the credited amount |
| Amount Paid | Amount debited, in the payment currency |
| Payment Currency | Currency of the debited amount |
| Payment Format | Transaction channel or payment format |
| Is Laundering | Binary target: 1 = labeled laundering, 0 = normal |

## 4. Tools and libraries

The Python notebook ran in Google Colab. pandas reads and cleans transactions; NumPy constructs identifiers, sorts arrays and indexes time windows. Numba compiles loops over sorted accounts and account pairs, so each transaction need not scan its entire history. SciPy stores sparse matrices. Scikit-learn fits the encoder and forests and computes metrics; Matplotlib creates the figures. Joblib saves fitted objects, and psutil reports available memory.

## 5. Data preprocessing

1. Load the CSV with bank identifiers as strings. Remove nine exact duplicate rows and check for missing values. The cleaned data contain **5,078,336** transactions: **5,073,159 normal and 5,177 laundering**.
2. Parse the timestamp, extract hour, and sort chronologically. Use the timestamps at approximately the 70th and 85th percentiles **of rows** as cutoffs. A transaction at either cutoff enters the later split; equal timestamps are not divided.
3. Construct history as described below. Fit the one-hot encoder only on the Training Set, ignoring unseen categories on transformation. Combine numerical, encoded and engineered features into float32 sparse CSR matrices and save one matrix and label vector per split.

| Chronological Split | Transactions | Normal | Laundering | Laundering rate | Purpose |
|---|---:|---:|---:|---:|---|
| Training Set | 3,554,647 | 3,551,791 | 2,856 | 0.0803% | Fit encoder and forests |
| Validation Set | 761,590 | 760,830 | 760 | 0.0998% | Select thresholds and configuration |
| Test Set | 762,099 | 760,538 | 1,561 | 0.2048% | Evaluate fixed decisions |

The Validation Set begins **2022-09-07 14:55** and the Test Set **2022-09-09 03:16** (dataset time). The split rule and class counts match the reference; individual transaction identities were not independently reconciled between runs. [Split counts](results/split_summary.csv)

## 6. Original features

| Inputs | Number of features |
|---|---:|
| Amount Received, Amount Paid, Hour | 3 |
| Receiving Currency, one-hot encoded | 15 |
| Payment Currency, one-hot encoded | 15 |
| Payment Format, one-hot encoded | 7 |
| **40 Original Features** | **40** |

Raw bank and account identifiers were not direct inputs in the reference model. In the new experiment they serve as keys for deriving behavior, then are dropped. The comparison does not test whether feeding raw identifiers to a forest would help.

## 7. Feature Engineering

| Feature category | Number of features |
|---|---:|
| Original Features | 40 |
| Activity Features | 8 |
| Historical Amount Features | 6 |
| Transaction and Account Relationship Features | 5 |
| Temporal Features | 1 |
| **Total Features** | **60** |

The unit of prediction remains **one transaction**. Sender and receiver histories are separate: an account sending to many recipients is not the same observation as an account receiving from many senders. For an event at time *t*, a trailing window of width *w* covers **[t − w, t)**. “Previous” means observed in this dataset, not necessarily the account’s lifetime history.

| Feature name | Definition | Calculation method | Potential AML relevance |
|---|---|---|---|
| `sender_tx_count_1h` | Recent outgoing activity | Count prior sends by this account in 1 h | Short sending bursts |
| `sender_tx_count_24h` | Daily outgoing activity | Count prior sends in 24 h | Sustained sending volume |
| `receiver_tx_count_1h` | Recent incoming activity | Count prior receipts in 1 h | Short inflow bursts |
| `receiver_tx_count_24h` | Daily incoming activity | Count prior receipts in 24 h | Sustained receiving volume |
| `sender_unique_receivers_24h` | Outgoing reach | Count distinct recipient accounts in prior 24 h | Distribution across counterparties |
| `receiver_unique_senders_24h` | Incoming reach | Count distinct sending accounts in prior 24 h | Concentration of funds from multiple sources |
| `sender_time_since_last_tx` | Gap since previous send | Seconds since last strictly earlier send; −1 if none | Rapid or infrequent sending |
| `receiver_time_since_last_tx` | Gap since previous receipt | Seconds since last strictly earlier receipt; −1 if none | Changes in receiving cadence |
| `sender_total_amount_24h` | Recent outgoing amount | Sum prior 24 h paid amounts by sender and payment currency; 0 if none | Scale of recent outflow |
| `receiver_total_amount_24h` | Recent incoming amount | Sum prior 24 h received amounts by receiver and receiving currency; 0 if none | Scale of recent inflow |
| `sender_avg_amount` | Historical mean payment | Mean of **all** earlier payments by sender in this currency; 0 if none | Usual outgoing size |
| `receiver_avg_amount` | Historical mean receipt | Mean of **all** earlier receipts by receiver in this currency; 0 if none | Usual incoming size |
| `sender_amount_ratio` | Current payment relative to history | Amount Paid / sender historical mean if mean > 0; otherwise 0 | Departure from usual payment size |
| `receiver_amount_ratio` | Current receipt relative to history | Amount Received / receiver historical mean if mean > 0; otherwise 0 | Departure from usual receipt size |
| `is_same_bank` | Within-bank transaction | 1 if From Bank = To Bank, else 0 | Distinguishes internal and interbank flows |
| `is_self_transfer` | Same account at both ends | 1 if the bank–account keys match, else 0 | Distinguishes self-transfers from transfers to others |
| `is_first_transfer` | New directed relationship | 1 if no strictly earlier transaction for this sender → receiver | New counterparty versus established relationship |
| `pair_tx_count_24h` | Recent pair activity | Count prior transactions for the same directed pair in 24 h | Repeated transfers to one recipient |
| `is_cross_currency` | Two currencies involved | 1 if payment and receiving currencies differ, else 0 | Distinguishes currency-changing transactions |
| `day_of_week` | Calendar day | Timestamp weekday: Monday = 0, Sunday = 6 | Possible differences in weekly activity |

**Example:** With earlier USD payments averaging $100, a $10,000 USD payment gives a sender amount ratio of **100**. If earlier USD payments averaged $10,000, the ratio is **1**. Amount histories are grouped by **account and currency**, so dollars and yen are not added as if they had the same unit. No currency conversion is performed. A large ratio is a contextual feature, not a laundering label.

## 8. Data Leakage prevention

An account key combines **bank ID and account ID**. For each account, currency group or directed pair, the notebook processes transactions in timestamp order. It computes history for **all rows at the same timestamp before adding any of them to history**. The current transaction’s own fields, including its amount, are available; its target is not a feature.

In the notebook’s toy example, a sender pays 100 at *t* = 0 s, then 200 and 300 at *t* = 1,800 s. Both simultaneous payments see **one prior send and a historical mean of 100**. Neither sees the other payment or the payment of 400 at *t* = 3,600 s. At 3,600 s, all three preceding payments are available. Assertions check window counts, distinct counterparties, elapsed time, historical means and sums, and pair features. A prefix test removes later events and checks that earlier account-activity outputs are unchanged.

The encoder learns only from the Training Set. Threshold Optimization uses only Validation Set labels; Test Set predictions use frozen thresholds. Histories can include **earlier transactions within the Validation Set or Test Set**, but not their labels: this assumes transactions become observable sequentially before the next prediction. These safeguards and toy checks exercise specific leakage risks, not an independent proof that the entire dataset is leakage-free.

## 9. Experimental design

| Design choice | 40 Original Features | 60 Total Features |
|---|---|---|
| Population and split | IBM HI-Small; chronological ~70/15/15 | Same file, split rule and reported class counts |
| Inputs | Transaction-level inputs | Same inputs plus 20 Engineered Features |
| Estimator | RandomForestClassifier | RandomForestClassifier |
| Trees / maximum depth | 50 / 15 | 50 / 15 |
| Random seed / parallel workers | 42 / 8 | 42 / 8 |
| Class Weighting | None or balanced | None or balanced |
| Threshold Optimization | Maximize validation F1-score | Same criterion, separately for each forest |
| Evaluation | Reported precision, recall, F1-score, AP, ROC-AUC and Test Set counts | Same measures; F2-score also reported for comparison |
| Evidence | Published project figures transcribed in the notebook | Models fitted and evaluated by this notebook |

The source of the 40-feature results is listed under References. Their F2-scores are derived from reported precision and recall. This is a matched-design comparison, **not** a controlled retraining of both feature sets in the same runtime.

## 10. Random Forest model configurations

| Model | Class weight | Decision Threshold |
|---|---|---|
| Baseline RF | None | Default 0.5 |
| Threshold RF | None | Maximize Validation Set F1-score using Baseline RF scores |
| Weighted RF | balanced | Default 0.5 |
| Weighted + Threshold RF | balanced | Maximize Validation Set F1-score using Weighted RF scores |

Class Weighting changes the fit: rarer training labels receive more weight. Threshold Optimization changes only the rule for raising an alert. Thus four configurations require just two fitted forests per feature set. In the evaluation code, default rules flag scores **> 0.5**; optimized rules flag scores **≥ the selected threshold**. The thresholds shown below are rounded for display, not for prediction.

## 11. Evaluation metrics

| Measure | Definition and interpretation |
|---|---|
| TP / FN | Labeled laundering transactions flagged / missed |
| FP / TN | Normal transactions flagged / not flagged |
| Total Alerts | TP + FP: transactions sent for review |
| Accuracy | (TP + TN) / all transactions; dominated by the normal class |
| Precision | TP / (TP + FP): fraction of alerts that are true detections |
| Recall | TP / (TP + FN): fraction of laundering detected |
| F1-score | 2TP / (2TP + FP + FN): balances precision and recall |
| F2-score | 5TP / (5TP + FP + 4FN): gives more weight to recall |
| Average Precision (AP) | Precision averaged over increases in recall as the cutoff varies; emphasizes where positives appear in the ranking |
| ROC-AUC | Probability a positive outranks a negative, counting tied scores as half; summarizes the ranking across cutoffs |

Precision with zero alerts is undefined; the implementation records zero. **Validation F1-score** determines the optimized thresholds and final configuration. F2-score is descriptive, not the optimization objective.


## 12. Validation results

| Features | Model | Threshold | Precision | Recall | F1-score | F2-score | AP | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40 | Baseline RF | 0.500000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0468 | 0.9089 |
| 40 | Threshold RF | 0.032536 | 0.0961 | 0.1868 | 0.1269 | 0.1571 | 0.0468 | 0.9089 |
| 40 | Weighted RF | 0.500000 | 0.0120 | 0.8197 | 0.0237 | 0.0567 | 0.0498 | 0.9109 |
| 40 | Weighted + Threshold RF | 0.961931 | 0.1373 | 0.1289 | 0.1330 | 0.1305 | 0.0498 | 0.9109 |
| 60 | Baseline RF | 0.500000 | 0.9671 | 0.1934 | 0.3224 | 0.2303 | 0.4245 | 0.9771 |
| 60 | Threshold RF | 0.192661 | 0.7961 | 0.3803 | 0.5147 | 0.4246 | 0.4245 | 0.9771 |
| 60 | Weighted RF | 0.500000 | 0.0588 | 0.7724 | 0.1092 | 0.2253 | 0.2581 | 0.9808 |
| 60 | Weighted + Threshold RF | 0.902984 | 0.3448 | 0.3171 | 0.3304 | 0.3223 | 0.2581 | 0.9808 |

[Validation comparison](results/validation_comparison.csv) · [Full 60-feature metrics and counts](results/validation_results_60.csv) · [Selected thresholds](results/thresholds.csv)

![Validation F1-score for all four configurations with 40 and 60 features](figures/validation_F1_score.png)

The best reference result was **Weighted + Threshold RF (0.1330)**. With 60 features, **Threshold RF reached 0.5147**: it detected 289 of 760 laundering transactions with 74 false alerts. Weighted + Threshold RF detected 241 with 458 false alerts. Threshold RF therefore led on the selection criterion **before** the Test Set was evaluated.

<details>
<summary>Validation diagnostics: precision, recall, F2-score, ranking and threshold selection</summary>

**Precision and coverage**

| Validation precision | Validation recall |
|---|---|
| ![Validation precision](figures/validation_Precision.png) | ![Validation recall](figures/validation_Recall.png) |

At a fixed cutoff of 0.5 the 60-feature Baseline RF trades recall for highly selective alerts; Weighted RF recovers many more positives.

**F2-score and AP**

| Validation F2-score | Validation AP |
|---|---|
| ![Validation F2-score](figures/validation_F2_score.png) | ![Validation AP](figures/validation_AP.png) |

Threshold RF also leads on validation F2-score with 60 features, although that was not the quantity optimized. Its AP is shared with Baseline RF.

![Validation ROC-AUC by feature set and configuration](figures/validation_ROC_AUC.png)

Weighted RF ranks slightly higher by ROC-AUC than Baseline RF with 60 features, but the ordering reverses by AP.

**Choosing a Decision Threshold on validation**

| Baseline RF threshold sweep | Weighted RF threshold sweep |
|---|---|
| ![Baseline RF threshold sweep](figures/baseline_threshold_optimization.png) | ![Weighted RF threshold sweep](figures/weighted_threshold_optimization.png) |

The vertical markers show the validation F1-score maximum for each score distribution: 0.192661 and 0.902984. The two numerical thresholds are not comparable measures of risk across models.

</details>

## 13. Final test results

Each row uses a fixed Decision Threshold. All eight configurations are shown on **762,099 transactions**, of which **1,561** were labeled laundering. AP and ROC-AUC refer to the underlying scores, not the thresholded labels.

**Classification performance**

| Features | Model | Threshold | Accuracy | Precision | Recall | F1-score | F2-score | AP | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 40 | Baseline RF | 0.500000 | 0.9980 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.1173 | 0.9469 |
| 40 | Threshold RF | 0.032536 | 0.9962 | 0.1807 | 0.2383 | 0.2055 | 0.2240 | 0.1173 | 0.9469 |
| 40 | Weighted RF | 0.500000 | 0.9176 | 0.0219 | 0.8994 | 0.0428 | 0.0999 | 0.1153 | 0.9459 |
| 40 | Weighted + Threshold RF | 0.961931 | 0.9973 | 0.2527 | 0.1653 | 0.1998 | 0.1776 | 0.1153 | 0.9459 |
| 60 | Baseline RF | 0.500000 | 0.9985 | 0.9466 | 0.2953 | 0.4502 | 0.3424 | 0.5153 | 0.9658 |
| 60 | Threshold RF | 0.192661 | 0.9981 | 0.5308 | 0.5016 | 0.5158 | 0.5072 | 0.5153 | 0.9658 |
| 60 | Weighted RF | 0.500000 | 0.9865 | 0.1174 | 0.8584 | 0.2066 | 0.3795 | 0.4588 | 0.9874 |
| 60 | Weighted + Threshold RF | 0.902984 | 0.9981 | 0.5498 | 0.3786 | 0.4484 | 0.4037 | 0.4588 | 0.9874 |

**Confusion matrix and investigation volume**

| Features | Model | TP | FP | FN | TN | Total Alerts |
| --- | --- | --- | --- | --- | --- | --- |
| 40 | Baseline RF | 0 | 0 | 1,561 | 760,538 | 0 |
| 40 | Threshold RF | 372 | 1,687 | 1,189 | 758,851 | 2,059 |
| 40 | Weighted RF | 1,404 | 62,654 | 157 | 697,884 | 64,058 |
| 40 | Weighted + Threshold RF | 258 | 763 | 1,303 | 759,775 | 1,021 |
| 60 | Baseline RF | 461 | 26 | 1,100 | 760,512 | 487 |
| 60 | Threshold RF | 783 | 692 | 778 | 759,846 | 1,475 |
| 60 | Weighted RF | 1,340 | 10,072 | 221 | 750,466 | 11,412 |
| 60 | Weighted + Threshold RF | 591 | 484 | 970 | 760,054 | 1,075 |

[Eight-configuration final comparison](results/final_comparison.csv) · [Per-configuration changes](results/test_comparison.csv) · [Full 60-feature test results](results/test_results_60.csv)

**Detection versus workload**

| True detections | False alerts |
|---|---|
| ![True detections](figures/test_TP.png) | ![False alerts](figures/test_FP.png) |

Compare like with like. Threshold RF finds 411 more positives while flagging 995 fewer normal transactions. Weighted RF at 0.5 instead gives up 64 detections while eliminating 52,582 false alerts.

Across the other configurations, Baseline RF moves from no alerts to 461 detections with 26 false alerts. Weighted + Threshold RF gains 333 detections and removes 279 false alerts; its *total* alerts nevertheless increase by 54 because true alerts also count toward workload.

<details>
<summary>Additional Test Set comparisons</summary>

**Operating points**

| Test precision | Test recall |
|---|---|
| ![Test precision](figures/test_Precision.png) | ![Test recall](figures/test_Recall.png) |

Among 60-feature configurations, Baseline RF is most precise and Weighted RF has the highest recall. Neither maximizes F1-score.

**Balance between precision and recall**

| Test F1-score | Test F2-score |
|---|---|
| ![Test F1-score](figures/test_F1_score.png) | ![Test F2-score](figures/test_F2_score.png) |

Threshold RF leads on both scores with 60 features. F2-score emphasizes missed detections more heavily.

**Misses and review queue**

| Missed laundering | Total alerts |
|---|---|
| ![Missed laundering](figures/test_FN.png) | ![Total alerts](figures/test_Alerts.png) |

Weighted RF misses fewer laundering transactions but has a much longer review queue.

**Ranking metrics**

| Test AP | Test ROC-AUC |
|---|---|
| ![Test AP](figures/test_AP.png) | ![Test ROC-AUC](figures/test_ROC_AUC.png) |

AP and ROC-AUC improve for each fitted forest relative to its 40-feature counterpart; changing only the cutoff leaves both unchanged.

![Test accuracy across configurations](figures/test_Accuracy.png)

The 40-feature Baseline RF achieves about 99.8% accuracy without detecting a single laundering transaction.

</details>

## 14. Precision–recall and ROC analysis

**Precision–recall curves: 60 Total Features only**

| Validation PR curve | Test PR curve |
|---|---|
| ![Validation PR curve](figures/PR_Curve_Validation.png) | ![Test PR curve](figures/PR_Curve_Test.png) |

The lines compare Baseline RF with Weighted RF, not the 40- and 60-feature experiments. The horizontal reference is the positive fraction of the relevant split. With so few positives, even a small fraction of normal transactions flagged can dominate the alert queue. Precision exposes this burden directly.

**ROC curves: 60 Total Features only**

| Validation ROC curve | Test ROC curve |
|---|---|
| ![Validation ROC curve](figures/ROC_Curve_Validation.png) | ![Test ROC curve](figures/ROC_Curve_Test.png) |

On the Test Set, Weighted RF has higher ROC-AUC (0.9874 vs. 0.9658) but lower AP (0.4588 vs. 0.5153). The metrics emphasize different parts of the ranking. Threshold RF uses the same scores as Baseline RF; Weighted + Threshold RF uses those of Weighted RF. Each threshold selects one operating point, not a new curve.

## 15. Feature importance analysis

| Rank | Baseline RF feature | Importance | Weighted RF feature | Importance |
| --- | --- | --- | --- | --- |
| 1 | `sender_time_since_last_tx` | 11.42% | `Payment Format_ACH` | 26.29% |
| 2 | `sender_amount_ratio` | 9.07% | `is_first_transfer` | 5.93% |
| 3 | `sender_avg_amount` | 9.05% | `sender_time_since_last_tx` | 5.78% |
| 4 | `Amount Received` | 6.52% | `pair_tx_count_24h` | 5.61% |
| 5 | `Amount Paid` | 6.42% | `sender_total_amount_24h` | 5.39% |

**Top 20 impurity-based importances**

| Baseline RF importance | Weighted RF importance |
|---|---|
| ![Baseline RF importance](figures/Baseline_RF_importance.png) | ![Weighted RF importance](figures/Weighted_RF_importance.png) |

The 20 Engineered Features account for 74.60% of total importance in Baseline RF and 55.09% in Weighted RF; the 40 Original Features account for 25.40% and 44.91%, respectively. The plots show only the top 20; these totals use all 60.

In Baseline RF, sender timing and the historical mean and amount ratio occupy the first three positions. In Weighted RF, the original ACH payment-format feature ranks first, followed by first-transfer status and sender timing. Features starting with `sender_` carry **42.12% / 28.79%** of importance in Baseline RF / Weighted RF; `receiver_` features carry **24.76% / 11.23%**. These prefix totals exclude pair and other shared features. Impurity importance can favor features with many possible splits and can divide credit among correlated variables. It is not a causal effect or a measured performance gain from removing a feature. [All 120 importance entries](results/feature_importance.csv)

## 16. Final model selection

**Final Selected Model: Threshold RF with 60 Features.** Its F1-score was highest on the Validation Set among the eight configurations. The Test Set was used to report the resulting performance, not to revise the choice.

| Selected model metric | Value |
| --- | --- |
| Decision Threshold (chosen on validation) | 0.192661173 |
| Validation F1-score | 0.5147 |
| Test Accuracy | 0.9981 |
| Test Precision | 0.5308 |
| Test Recall | 0.5016 |
| Test F1-score | 0.5158 |
| Test F2-score | 0.5072 |
| Test AP | 0.5153 |
| Test ROC-AUC | 0.9658 |
| Test TP | 783 |
| Test FP | 692 |
| Test FN | 778 |
| Test TN | 759,846 |
| Test Total Alerts | 1,475 |

**Comparison A — same configuration:** Threshold RF with 40 vs. 60 features. Relative changes below use the **40-feature value as denominator**; for scores, the absolute difference is expressed on the 0–1 scale.

| Test metric | 40 features | 60 features | Absolute change | Relative change |
| --- | --- | --- | --- | --- |
| TP | 372 | 783 | +411 | +110.48% |
| FP | 1,687 | 692 | -995 | -58.98% |
| Alerts | 2,059 | 1,475 | -584 | -28.36% |
| F1-score | 0.205525 | 0.515810 | +0.310285 | +150.97% |
| AP | 0.117346 | 0.515297 | +0.397951 | +339.13% |

**Comparison B — selected model vs. selected model:** the 40-feature experiment selected Weighted + Threshold RF, whereas this experiment selected Threshold RF. This comparison changes both inputs and rule, so it is **not** an estimate of the feature-only difference.

| Test metric | 40: Weighted + Threshold RF | 60: Threshold RF |
| --- | --- | --- |
| Precision | 0.2527 | 0.5308 |
| Recall | 0.1653 | 0.5016 |
| F1-score | 0.1998 | 0.5158 |
| AP | 0.1153 | 0.5153 |
| TP | 258 | 783 |
| FP | 763 | 692 |
| FN | 1,303 | 778 |
| Alerts | 1,021 | 1,475 |

On the same 60 features, Weighted RF catches 1,340 laundering transactions rather than 783, but produces 10,072 false alerts rather than 692. A team prioritizing recall might prefer that trade-off; the experiment did not measure the cost or staffing needed to support it.

## 17. Discussion

**What the results show.** With no change to the fitted reference scores, moving the 40-feature Baseline RF cutoff increased detections from zero to 372, but AP stayed at 0.1173. With 60 features, AP rose to 0.5153 and even the default Baseline RF detected 461 positives. Thus the gain cannot be explained solely by a more permissive cutoff. For Threshold RF the review queue shrank by 28.36% while detections more than doubled. This is a count of alerts avoided, not a measured saving in dollars or investigator hours.

**What might explain it.** Account histories give the same amount or payment format different meanings for different accounts. That interpretation is consistent with the feature rankings, but individual causes are not isolated. Class Weighting shifted the operating point toward broader coverage. After adding history, the best validation cutoff on the unweighted scores gave **both** higher precision and higher recall than the best validation F1 cutoff on weighted scores. This explains the selection under F1; it does not establish that Class Weighting is generally harmful.

## 18. Limitations

- One synthetic dataset and one chronological Test Set do not establish performance at a real institution. The laundering rate also differs across splits, affecting precision and AP.
- Of the 1,561 test positives, 778 were missed by the selected configuration. Precision and recall describe labeled transactions, not completed investigations.
- The 40-feature models were not retrained in the same environment. Matching split logic, counts and forest settings do not establish record-by-record identity. Library versions and runtime conditions could differ.
- Historical features depend on prior data availability, account identity and prompt observation of earlier events. At the start of observation, little or no history is available. A first **observed** transfer need not be a first-ever transfer.
- No feature-level ablation, external validation or real-world cost study was performed. Validation F1-score is a selection convention, not necessarily the objective of an AML review team. Feature importance alone cannot establish an individual feature’s contribution.

## 19. Research conclusions

Behavioral context improved both the ranking of transactions and the decisions made at validation-selected thresholds in the reported HI-Small experiment. The strongest F1 result came from **Threshold RF with 60 Features**. Compared with the same rule using 40 features, it flagged fewer legitimate transactions while detecting more labeled laundering. These are results for this evaluation period, not evidence of readiness for deployment.

## 20. Future work

1. **Control the comparison:** retrain both feature sets in the same runtime, repeat the evaluation on rolling time windows, and test on other synthetic or appropriately governed real datasets.
2. **Identify useful information:** ablate feature groups, calculate permutation importance and use SHAP analysis to examine individual predictions. Test additional transaction-network features and currency-normalized amounts.
3. **Change the decision objective:** compare F2-score-based and recall-constrained Threshold Optimization with cost-sensitive evaluation under a fixed investigation budget.
4. **Compare models:** tune hyperparameters and evaluate Gradient Boosting, XGBoost and LightGBM on matching feature sets and splits. These are proposed extensions, not results from this notebook.

## 21. Repository structure and reproduction

- **Repository root**: [README.md](README.md) and `.gitignore`
  - [notebooks/](notebooks/): [aml_feature_engineering.ipynb](notebooks/aml_feature_engineering.ipynb), the Colab workflow
  - [results/](results/): nine exported CSVs, including [training times](results/training_summary.csv), [thresholds](results/thresholds.csv) and the [final comparison](results/final_comparison.csv)
  - [figures/](figures/): 25 PNGs covering operating points, ranking, threshold sweeps and feature importance

1. Download and extract **HI-Small_Trans.csv** from the dataset link below. Open the notebook in Google Colab. The raw CSV, fitted forests and processed matrices are not tracked by Git.
2. Place the file at `/content/HI-Small_Trans.csv` or edit `DATA_PATH` in the dataset cell. Use a Python runtime with pandas, NumPy, SciPy, scikit-learn, Numba, Matplotlib, joblib and psutil. The recorded run used **scikit-learn 1.6.1**.
3. Run the cells in order: clean and split, construct features, run the toy checks, encode, train, select thresholds, evaluate once on test, and export. The models alone took **1,047.84 s** (Baseline RF) and **810.79 s** (Weighted RF), approximately **31 minutes combined**. That excludes preprocessing and plotting.
4. The notebook writes split matrices and labels, feature names and encoder, fitted forests, validation scores, comparison CSVs and PNGs under `/content/AML_Feature_Engineering/`. The last cell downloads the results archive. To inspect the existing experiment, use the tracked CSVs and figures instead of retraining.

## 22. References

- [IBM Transactions for Anti-Money Laundering (Kaggle)](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml) — synthetic data source.
- [Bingzhang (Jerry) Li: AML Transaction Detection](https://github.com/jerry-lbz/AML-Transaction-Detection) — source of the reported 40-feature baseline and evaluation design. The source repository may require access; its reported values are also recorded in this repository’s notebook and comparison CSVs.
