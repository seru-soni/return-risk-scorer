# Return-Risk Scorer (Razorpay AI Buildathon 2026)
**Track:** AI Risk Manager | **Design Paradigm:** Defense-Only Risk Intelligence

---

## 1. Problem Statement

Given an e-commerce order's features (such as item category, discount depth, payment method, customer tenure, return history, and delivery transit parameters), predict the probability that the order will be returned, and use an explicit business cost model (rather than arbitrary 0.50 accuracy thresholds) to determine which orders are financially worth flagging for merchant review.

The system is strictly **defense-only**: it scores and surfaces risk intelligence to merchants for informed verification (e.g., proactive sizing confirmation, delivery address re-check). It **never** takes autonomous actions against customers, cancels orders, or degrades the checkout flow.

---

## 2. Why Synthetic Data Was Used

Real-world e-commerce transaction logs contain sensitive Personally Identifiable Information (PII) including customer names, phone numbers, delivery addresses, and proprietary merchant margin structures. 

To ensure complete privacy, regulatory compliance, and open auditability for the hackathon, we engineered a realistic synthetic dataset generator (`data/generate_data.py`) synthesizing 6,000 orders. The generator models realistic non-linear behavioral correlations:
- Strong correlation between a customer's historical return rate and future return likelihood.
- Sizing sensitivity in Apparel and Footwear categories.
- Impulse purchasing and return risk driven by deep discounts (>40%).
- Friction differences between Cash-on-Delivery (COD) and upfront digital payment methods (UPI, Cards).
- Delivery transit delays compounding return remorse.
- Controlled Gaussian noise to ensure the problem remains learnable yet non-trivially separable (ROC-AUC ~0.72).

---

## 3. End-to-End Architecture Diagram

```
+-----------------------------------------------------------------------------------+
|                            DATA GENERATION LAYER                                  |
|                                                                                   |
|  [ data/generate_data.py ]                                                         |
|         |                                                                         |
|         v                                                                         |
|  [ data/orders.csv ] (6,000 orders, 13 features + target 'returned', 38.52% rate) |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------+-----------------------------------------+
|                         TRAINING & COST TUNING PIPELINE                           |
|                                                                                   |
|  [ src/train.py ]                                                                 |
|         |                                                                         |
|         +--> 1. Preprocessing & Label Encoding (category, payment_method)         |
|         |                                                                         |
|         +--> 2. Stratified Split (60% Train: 3,600 | 20% Val: 1,200 | 20% Test: 1,200)|
|         |                                                                         |
|         +--> 3. Train Baseline (StandardScaler + LogisticRegression @ 0.50)       |
|         |                                                                         |
|         +--> 4. Train Main Model (RandomForest: 350 trees, max_depth=9)          |
|         |       * Explicitly NO class_weight="balanced" to avoid double-weighting  |
|         |                                                                         |
|         +--> 5. Cost-Optimal Threshold Tuning (Validation Set ONLY)               |
|         |       * Sweep t in [0.01, 0.99] to minimize: Total Cost = FP*45 + FN*260|
|         |       * Optimal Validation Threshold: t* = 0.1500                       |
|         |                                                                         |
|         +--> 6. Untouched Test Evaluation (1,200 held-out samples)                |
|         |       * Evaluate Default (0.50) vs Cost-Tuned (0.15)                    |
|         |       * 4-Strategy Cost Comparison & Diagnostics Generation             |
+-----------------------------------------+-----------------------------------------+
                                          |
        +---------------------------------+---------------------------------+
        |                                                                   |
        v                                                                   v
+-------+-----------------------------+           +-------------------------+-------+
|             SAVED ARTIFACTS         |           |       PER-ORDER EXPLAINABILITY  |
|                                     |           |                                 |
|  [ models/model.pkl ]               |           |  [ src/explain.py ]             |
|  [ models/encoders.pkl ]            |           |         |                       |
|  [ models/threshold.pkl ] (0.1500)  |           |         +--> TreeExplainer SHAP |
|  [ outputs/metrics.json ]           |           |         +--> Top 4 Signed Factor|
|  [ outputs/confusion_matrix.png ]   |           |              Attributions       |
|  [ outputs/roc_pr_curves.png ]      |           +-------------------------+-------+
|  [ outputs/feature_importance.png ] |                                     |
|  [ outputs/test_predictions.csv ]   |                                     |
+-------+-----------------------------+                                     |
        |                                                                   |
        +---------------------------------+---------------------------------+
                                          |
                                          v
+-----------------------------------------+-----------------------------------------+
|                         INTERACTIVE USER INTERFACE                                |
|                                                                                   |
|  [ app.py (Streamlit Multi-Tab Dashboard) ]                                       |
|         |                                                                         |
|         +--> Tab 1: Score an Order (Manual Entry / Sample Lookup + SHAP Bars)     |
|         |                                                                         |
|         +--> Tab 2: Model Performance, Cost Analysis & Transparent Exception List |
+-----------------------------------------------------------------------------------+
```

---

## 4. Why Threshold Tuning is Separated from Class Weighting (The Double-Correction Problem)

In imbalanced classification problems with asymmetric business costs, practitioners frequently make the mistake of simultaneously setting `class_weight="balanced"` in the model and then performing cost-based decision threshold tuning on the output probabilities.

### Why this is mathematically harmful:
1. **Probability Distortion:** Setting `class_weight="balanced"` artificially skews the tree split criteria, training the model on a distorted prior distribution. The predicted probabilities $P(Y=1|X)$ are no longer calibrated empirical probabilities of the real-world data generating process.
2. **Double-Correction:** Cost-optimal threshold tuning analytically shifts the decision boundary according to the loss ratio:
   $$\text{Optimal Threshold } t^* \approx \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{45}{45 + 260} \approx 0.1475$$
   If the model's internal weights were already inflated by class-weight balancing, the pipeline penalizes false positives twice, destroying probability calibration and resulting in sub-optimal decision boundaries.
3. **Clean Separation:** In our architecture, the Random Forest is trained on natural posterior frequencies to output uncorrupted risk probabilities, while the business trade-off ($C_{\text{FP}}=45$ vs $C_{\text{FN}}=260$) is resolved downstream during validation threshold selection.

---

## 5. Actual Evaluation Results & Cost Analysis

The numbers below were generated by running `src/train.py` on the held-out, untouched test set ($N=1,200$ orders, actual return rate = $38.50\%$):

### Model Performance Comparison (Test Set)

| Model & Strategy | Decision Threshold | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Total Test Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline: Logistic Regression** | 0.5000 | 63.93% | 42.21% | 0.5085 | 0.7144 | 0.5987 | ₹74,370.00 |
| **Random Forest (Standard Threshold)** | 0.5000 | 62.91% | 41.13% | 0.4974 | 0.7191 | 0.5941 | ₹75,760.00 |
| **Random Forest (Cost-Tuned Threshold) ⭐** | **0.1500** | **39.33%** | **98.92%** | **0.5628** | **0.7191** | **0.5941** | **₹33,025.00** |

### Confusion Matrix Breakdown (Test Set)

- **Standard Threshold ($t = 0.50$):**
  - True Negatives (TN): $626$ | False Positives (FP): $112$
  - False Negatives (FN): $272$ | True Positives (TP): $190$
  - *Financial Loss:* $(112 \times ₹45) + (272 \times ₹260) = ₹5,040 + ₹70,720 = \mathbf{₹75,760.00}$

- **Cost-Tuned Threshold ($t = 0.15$):**
  - True Negatives (TN): $33$ | False Positives (FP): $705$
  - False Negatives (FN): $5$ | True Positives (TP): $457$
  - *Financial Loss:* $(705 \times ₹45) + (5 \times ₹260) = ₹31,725 + ₹1,300 = \mathbf{₹33,025.00}$

### Four-Strategy Financial Cost Comparison (Test Set)

| Strategy | Operational Description | False Positives (Friction) | False Negatives (Missed Returns) | Total Incurred Business Loss | Savings vs Baseline |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Strategy 1: Flag Nothing** | Passive baseline (all orders allowed blindly) | 0 | 462 | **₹120,120.00** | 0.00% (Baseline) |
| **Strategy 2: Flag Everything** | Naive baseline (indiscriminately review every order) | 738 | 0 | **₹33,210.00** | 72.35% |
| **Strategy 3: Standard Model (t=0.50)** | Standard symmetric ML classifier | 112 | 272 | **₹75,760.00** | 36.93% |
| **Strategy 4: Cost-Tuned Model (t=0.15)** | **Risk Manager Cost-Optimal Policy** | **705** | **5** | **₹33,025.00** | **72.51%** |

#### Key Cost Savings:
- **72.51% cost reduction** compared to doing nothing (saving **₹87,095.00** per 1,200 orders).
- **56.41% cost reduction** compared to traditional 0.50 machine learning cutoff.
- **0.56% cost reduction** over naive "flag everything" review, saving manual merchant friction on cleanly verified orders.

---

## 6. Honest Limitations

1. **Modest Margin Over Naive "Flag Everything":** At an asymmetric cost ratio of $5.78\times$ (₹260 missed return vs ₹45 review), missing a return is extremely expensive relative to a review. Consequently, the optimal decision boundary flags most uncertain orders, yielding a modest financial delta (0.56% / ₹185 on 1,200 orders) over reviewing everything. As merchant review costs increase or model discrimination improves, this delta widens.
2. **Residual Missed Returns (5 False Negatives):** Even at the aggressive 0.15 threshold, 5 actual returns were missed in the held-out test set due to unmodeled real-world variance. These orders are openly published in the Streamlit **Transparent Exception List** tab for continuous auditing.
3. **Illustrative Cost Parameters:** The ₹45 review and ₹260 return loss figures are illustrative assumptions. In production, merchants can calibrate these constants to reflect their specific logistics contracts and category gross margins.
4. **Synthetic Data Realism:** While the synthetic generator models non-linear interactions, real-world returns are subject to shifting seasonal trends, return fraud rings, and courier telemetry changes.

---

## 7. How to Run the Project

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Generate the Synthetic Dataset
```bash
python3 data/generate_data.py
```
*Output: Generates `data/orders.csv` (6,000 rows, ~38.5% return rate).*

### Step 3: Run Model Training & Cost Optimization Pipeline
```bash
python3 src/train.py
```
*Output: Trains models, performs validation threshold sweep, evaluates held-out test set, saves artifacts in `models/`, and generates plots & metrics in `outputs/`.*

### Step 4: Run Per-Order Explainability Sanity Check
```bash
python3 src/explain.py
```
*Output: Verifies SHAP TreeExplainer calculation and outputs signed factor contributions for a sample transaction.*

### Step 5: Launch Streamlit Dashboard
```bash
streamlit run app.py
```
*Access the dashboard at `http://localhost:8501`.*

---

## 8. Track Requirement Compliance Checklist

| Hackathon Requirement | Where Satisfied in Project | Verification Details |
| :--- | :--- | :--- |
| **Measured Precision & Recall on Held-Out Data** | `src/train.py`, `outputs/metrics.json`, `app.py` Tab 2 | Strict 60/20/20 stratified split. Test set held untouched until final evaluation. Test Recall: 98.92%, Test Precision: 39.33%, ROC-AUC: 0.7191. |
| **Honest False-Positive & False-Negative Cost Model** | `src/train.py`, `outputs/metrics.json`, `app.py` Tab 2 | Explicit cost function ($C_{\text{FP}}=45$, $C_{\text{FN}}=260$, ratio $5.78\times$). 4-strategy comparison table showing exact INR impact. |
| **Visible False-Negative Exception List** | `app.py` Tab 2 ("Transparent Exception List") | Full table of all 5 missed test returns visibly exposed with raw attributes for auditability. |
| **Per-Order Explainability Engine** | `src/explain.py`, `app.py` Tab 1 | `shap.TreeExplainer` factor attribution outputting top 4 signed positive/negative risk drivers per order. |
| **Defense-Only System Behavior** | `app.py` UI Headers & Verdict Badges | Outputs `FLAGGED FOR MERCHANT REVIEW` vs `NOT FLAGGED`. No autonomous checkout blocking or customer disruption. |
| **Zero-Error Clean Execution** | `requirements.txt`, full codebase | Runs end-to-end cleanly with pinned compatible packages on Python 3. |
