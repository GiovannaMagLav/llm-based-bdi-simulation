
# Data Dictionary

Description of attributes present in the experimental results file.

| Column | Type | Description |
|---|---|---|
| Model | categorical | Name of the LLM that generated the results in this row (Llama3/Gemma3/Mistral) |
| Input Context | categorical | Type of input data provided to the model (Instagram data/biodemographic data) |
| LLM Role | categorical | Role assigned to the model during inference (Expert/Subject) |
| acc_depression_HL | float | Accuracy of predicting higher levels of depression (`moderate` and `severe`). |
| acc_intensity | float | Overall accuracy of depression intensity prediction. |
| score_MAE | float | Mean Absolute Error (MAE) between predicted and actual BDI-II responses. |
| prop_0 | float | Proportion of predicted responses with value `0` in the BDI-II scale. |
| prop_1 | float | Proportion of predicted responses with value `1` in the BDI-II scale. |
| prop_2 | float | Proportion of predicted responses with value `2` in the BDI-II scale. |
| prop_3 | float | Proportion of predicted responses with value `3` in the BDI-II scale. |
| acc_item_1 ... acc_item_21 | float | Prediction accuracy for each individual BDI-II questionnaire item. |
| acc_depr_t | float | Overall accuracy considering all depression levels (`minimal`, `mild`, `moderate`, and `severe`). |
| precision | float | Precision of the overall depression level classification. |
| recall | float | Recall of the overall depression level classification. |
| f1_score | float | F1-score of the overall depression level classification. |
| weighted_f1_score | float | Weighted F1-score considering class support. |
| normalized_entropy | float | Normalized entropy of the predicted response distributions. |

## Metrics by Depression Level

### Mild

| Column | Type | Description |
|---|---|---|
| acc_mild | float | Accuracy of the `mild` depression classification. |
| precision_mild | float | Precision of the `mild` depression classification. |
| recall_mild | float | Recall of the `mild` depression classification. |
| f1_mild | float | F1-score of the `mild` depression classification. |
| count_mild | integer | Absolute number of individuals classified as `mild`. |
| prop_mild | float | Proportion of individuals classified as `mild`. |

### Moderate

| Column | Type | Description |
|---|---|---|
| acc_moderate | float | Accuracy of the `moderate` depression classification. |
| precision_moderate | float | Precision of the `moderate` depression classification. |
| recall_moderate | float | Recall of the `moderate` depression classification. |
| f1_moderate | float | F1-score of the `moderate` depression classification. |
| count_moderate | integer | Absolute number of individuals classified as `moderate`. |
| prop_moderate | float | Proportion of individuals classified as `moderate`. |

### Severe

| Column | Type | Description |
|---|---|---|
| acc_severe | float | Accuracy of the `severe` depression classification. |
| precision_severe | float | Precision of the `severe` depression classification. |
| recall_severe | float | Recall of the `severe` depression classification. |
| f1_severe | float | F1-score of the `severe` depression classification. |
| count_severe | integer | Absolute number of individuals classified as `severe`. |
| prop_severe | float | Proportion of individuals classified as `severe`. |

### Minimal

| Column | Type | Description |
|---|---|---|
| acc_minimal | float | Accuracy of the `minimal` depression classification. |
| precision_minimal | float | Precision of the `minimal` depression classification. |
| recall_minimal | float | Recall of the `minimal` depression classification. |
| f1_minimal | float | F1-score of the `minimal` depression classification. |
| count_minimal | integer | Absolute number of individuals classified as `minimal`. |
| prop_minimal | float | Proportion of individuals classified as `minimal`. |

## Notes

- Classification metrics follow standard machine learning definitions.
- Depression severity levels follow the BDI-II categorization:
  - `minimal`
  - `mild`
  - `moderate`
  - `severe`
- All proportional values range from `0` to `1`.


