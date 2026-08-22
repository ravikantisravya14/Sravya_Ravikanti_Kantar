# Kantar Fraud Detection Case Study

**Candidate:** Sravya Ravikanti

## Executive Summary
I analyzed 50,000 user registrations covering 1–30 January 2025. The main anomaly occurs on **11 January 2025 between 01:00 and 04:00**. In those three hours, 728 users registered and 514 were labelled as fraud, giving a **70.6% fraud rate**. Outside this period, the fraud rate is about **4.0%**.

For label-free detection, the same period is visible from registration volume alone and is also ranked as the most unusual period by an Isolation Forest built on hourly aggregated behavior.

For the classification task, I compared Logistic Regression and Random Forest. I used a train/validation/test setup, selected the classification threshold using validation data, and also checked performance on a later time period. Logistic Regression was selected as the final model because it achieved slightly better ROC-AUC and PR-AUC, while Random Forest had only a marginally higher F1 score. Logistic Regression was also easier to interpret and showed slightly stronger ranking performance on the later-time holdout.

## Dataset Overview
- 50,000 users and 13 columns.
- Registration period: 1 January 2025 to 30 January 2025.
- 2,500 fraud cases, so fraud represents 5.0% of the data.
- No duplicate user IDs or duplicate rows.
- `education_level` contains 4,895 missing values. For modeling, these missing education values are retained as a separate categorical level rather than being filled with the most common value.
- `user_id` is excluded from modeling because it is only an identifier.

Because fraud is only 5% of the data, I do not use accuracy as the main evaluation metric. Precision, recall, F1 and PR-AUC are more informative.

# Task 1 — Anomaly Detection

## Method
I first grouped registrations by day to find suspicious dates. I then moved to hourly data to identify a more precise start and end time. I reviewed both registration volume and fraud rate.

## Finding
11 January has a clear increase in fraud. The hourly view shows three consecutive unusual hours:

| Hour | Registrations | Fraud | Fraud rate |
|---|---:|---:|---:|
| 01:00–02:00 | 246 | 177 | 71.95% |
| 02:00–03:00 | 250 | 172 | 68.80% |
| 03:00–04:00 | 232 | 165 | 71.12% |

Together, the period contains **728 registrations and 514 fraud cases**, giving a **70.60% fraud rate**. The fraud rate outside this period is about **4.0%**, so the anomaly is roughly **17.5 times higher** than the background rate.

The hour before the event (00:00) has a 3.17% fraud rate and the hour after it (04:00) has a 4.84% fraud rate. This supports using **01:00–04:00** as the anomaly window.

## Detecting a Similar Event Without Labels
In a live system, the fraud label may not be available immediately. I would therefore monitor registrations in short time windows such as 15, 30 or 60 minutes.

Useful signals include:
- registration count and registration velocity;
- average/median registration duration;
- age distribution;
- changes in email domain, operating system and device mix;
- changes in job title and education distributions.

As a simple first alert, I used a robust z-score based on the median and median absolute deviation (MAD) of hourly registration volume. Normal hourly traffic is centered around 68 registrations, while the three attack hours contain 232–250 registrations. The three attack hours have robust z-scores around 18–20, while the next-highest hour is only around 3, making the attack clearly distinguishable using registration volume alone

I also used Isolation Forest on hourly aggregated behavior. The same three hours receive the highest anomaly scores. This gives a second signal that does not depend on `is_fraud`.

A practical production setup could combine a simple registration-volume alert with a multivariable anomaly score. Other methods such as EWMA/CUSUM, change-point detection, or distribution-shift measures could be added if longer-term changes need to be monitored.

# Task 2 — Fraud Classification

## Feature Engineering
I used the available demographic, device and registration features and excluded `user_id`.

From `registration_timestamp`, I created:
- hour represented with sine/cosine features;
- day of week;
- weekend flag.

I intentionally did not use the exact date/day-of-month in the main model. Since the largest fraud event happens on one specific date, an exact date feature could allow the model to memorize that event rather than learn patterns that may generalize to future fraud.

## Validation Strategy
For model development, I used a stratified 70/15/15 train/validation/test split.

- Training data is used to fit preprocessing and models.
- Validation data is used to choose the classification threshold.
- Test data is used once for the final comparison.

Preprocessing is handled inside scikit-learn pipelines. Numerical features are scaled and categorical features are one-hot encoded using transformations fitted only on the training data, which prevents information from the validation or test sets leaking into model training.

I also performed a separate time-based check by training on the earliest 80% of registrations and evaluating on the latest 20%. This is useful because a real fraud model must work on future registrations, not only random records from the same period.

## Models
I compared two models:

1. **Logistic Regression** — simple, interpretable baseline.
2. **Random Forest** — able to capture nonlinear relationships and feature interactions.

I did not use oversampling automatically. Instead, I focused on suitable fraud metrics and threshold selection.

## Model Comparison
Results on the final test set using thresholds selected from validation data:

| Model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.280 | 0.965 | 0.764 | 0.683 | 0.680 | 0.681 | 0.968 |
| Random Forest | 0.262 | 0.958 | 0.755 | 0.678 | 0.688 | 0.683 | 0.961 |

Random Forest has marginally higher recall and F1 at its selected threshold, while Logistic Regression has slightly stronger ROC-AUC and PR-AUC. Since the differences in classification performance are small, interpretability and temporal robustness also influence the final model choice.

On the later-time holdout, Logistic Regression also performs slightly better:
- Logistic Regression: ROC-AUC ≈ 0.956, PR-AUC ≈ 0.664
- Random Forest: ROC-AUC ≈ 0.948, PR-AUC ≈ 0.644

For this reason, I selected **Logistic Regression** as the final model for the exercise.

## Threshold Selection
I did not assume that 0.50 is the best threshold. The Logistic Regression threshold of about **0.298** was chosen on validation data to maximize F1.

This is only an example operating point. In production, the threshold should depend on business costs:

- A lower threshold catches more fraud but creates more false positives.
- A higher threshold reduces false positives but allows more fraud to pass.

If manual review is available, a two-threshold approach could also be used: low-risk users are allowed, high-risk users are blocked, and uncertain cases are reviewed.

## Explainability
The Logistic Regression coefficients show that education level, job title, operating system and email domain are among the strongest predictive signals in this dataset. For example, categories such as PhD, Masters, Director, Android and Outlook are positively associated with predicted fraud probability, while High School, Mid-Level, Gmail, Junior and iOS show negative associations.

These are **associations in this dataset only**. They should not be treated as causal rules, and any production use of demographic or sensitive attributes would require an appropriate fairness and policy review.

## Error Analysis
At the selected Logistic Regression threshold, the test set contains **118 false positives** and **120 false negatives**.

False negatives are particularly concentrated among Gmail users, which account for roughly two-thirds of missed fraud cases. False positives are more distributed across Gmail and Outlook accounts and occur across several senior job-title categories.

These results show that the available features do not perfectly separate fraudulent and legitimate users and that some categories contain substantial overlap. A single categorical feature should therefore not be used as a fraud rule by itself.

In production, reviewed outcomes should be logged and used to improve features, thresholds and future model versions. The lower PR-AUC on the later-time holdout also reinforces the need for time-based validation and drift monitoring.

## Production Considerations
A simple production flow could be:

1. Receive a new registration.
2. Apply the exact same feature-engineering, scaling and categorical-encoding pipeline used during training.
3. Generate a fraud probability.
4. Apply an allow/review/block threshold policy.
5. Log the prediction and final decision.
6. Monitor registration traffic in short time windows for unusual spikes or behavior changes.
7. Track feature drift, prediction drift, precision/recall when labels become available, false-positive rate and model latency.
8. Retrain and re-evaluate the model as fraud behavior changes.

The two tasks work well together: the supervised classifier can detect patterns already present in labelled history, while anomaly detection can flag new behavior before labels are available.

# Further Steps
If I had more time or additional data, I would prioritize:

1. **Add stronger fraud signals:** IP address, device/browser fingerprint, user agent, geography, CAPTCHA results and registration velocity per IP/device.
2. **Look for connected accounts:** repeated identity information, multiple accounts from the same device/IP, and shared infrastructure between suspicious users.
3. **Use later behavioral outcomes:** survey completion quality, response consistency, later bans and confirmed fraud outcomes.
4. **Choose thresholds using real business costs:** quantify the cost of missed fraud, manual review and incorrectly blocking legitimate users.
5. **Improve time-based monitoring:** use rolling validation and drift alerts to check whether model performance changes over time.
6. **Monitor changing fraud behavior:** fraud patterns may adapt to existing rules, so confirmed new cases should be used in future model updates.

## Conclusion
The dataset contains a clear three-hour fraud event on **11 January 2025 from 01:00 to 04:00**. The same period can also be detected without labels by monitoring registration volume and multivariable behavior.

For supervised fraud detection, Logistic Regression is a strong choice for this exercise because it provides strong ROC-AUC and PR-AUC, straightforward interpretation, and slightly better ranking performance on the later-time holdout than Random Forest.
In production, I would combine the classifier with anomaly monitoring and continue evaluating performance over time.
