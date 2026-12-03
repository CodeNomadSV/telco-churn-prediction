# Telco Customer Churn Prediction

An end-to-end machine learning project that ranks telecom customers by churn risk and evaluates how many actual churners a retention team could reach with a limited outreach budget.

## Results

The holdout test set contained 1,409 customers, including 374 churners (26.5%). Logistic regression was selected by validation average precision (AP).

| Model | Validation AP |
| --- | ---: |
| Class-prior baseline | 0.265 |
| Logistic regression | **0.642** |
| Random forest | 0.635 |

| Holdout test metric | Result |
| --- | ---: |
| ROC AUC | 0.843 |
| Average precision | 0.634 |
| Precision at validation F1 threshold | 56.6% |
| Recall at validation F1 threshold | 68.4% |
| F1 at validation F1 threshold | 0.620 |

![Test precision-recall curve and confusion matrix](reports/evaluation.png)

With capacity to contact the top 20% by model score, the test simulation would flag 281 customers. Of those, 190 had actually churned, yielding **67.6% precision**, **50.8% recall**, and **2.55× lift** over random selection. This estimates how well the model prioritizes outreach. The sample contains no treatment outcomes to estimate how many customers would stay after being contacted.

## Data and validation

The [IBM Telco Customer Churn sample](https://github.com/IBM/watsonx-ai-samples/blob/master/cpd4.5/data/customer_churn/WA_FnUseC_TelcoCustomerChurn.csv) contains 7,043 customer records. The download script fetches the source CSV. The repository excludes the raw data and serialized model.

- Customer IDs are excluded from model features. Blank `TotalCharges` values are treated as missing.
- A seeded stratified split allocates 60% to training, 20% to validation, and 20% to testing. Imputation, scaling, and one-hot encoding are fitted on training data.
- Validation AP selects the model. Validation F1 selects the decision threshold (0.385). Test results evaluate the resulting model and threshold.
- The dataset does not provide a usable timeline for a forward-looking split. A deployment study would need dated feature snapshots and outcomes, out-of-time validation, and checks for calibration and demographic performance.

## Reproduce on Windows (PowerShell)

Use Python 3.12. Run from the root of the extracted or cloned project.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe predict.py data/telco.csv
```

The last command demonstrates batch scoring with the sample CSV. For new customers, supply a CSV with the same feature columns. Both `Churn` and `customerID` are optional at scoring time. The output includes the churn score and a flag based on the validation F1 threshold. Load serialized models only from trusted sources.

The training script writes the model, metrics and chart to `artifacts/`. The checked-in `reports/` folder contains the evaluated results.

## بازتولید و توضیح برای مصاحبه

با دستورهای بالا داده را دانلود کن، مدل را آموزش بده و خروجی `artifacts/predictions.csv` را باز کن. برای توضیح پروژه از این سؤال شروع کن که «اگر تیم نگهداشت فقط بتواند با ۲۰٪ مشترک‌ها تماس بگیرد، مدل چه کمکی می‌کند؟» فرق بین Recall در آستانهٔ انتخاب‌شده و Recall در سناریوی ظرفیت ۲۰٪ را با اعداد جدول توضیح بده. اولی از یک آستانهٔ ثابت استفاده می‌کند و دومی از رتبه‌بندی امتیازها.
