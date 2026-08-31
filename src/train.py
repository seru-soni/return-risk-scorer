#!/usr/bin/env python3
"""
src/train.py - Training, Cost-Optimal Threshold Tuning & Evaluation Pipeline
Return-Risk Scorer (Razorpay AI Buildathon 2026, AI Risk Manager track)

Key Principles:
1. Stratified 60/20/20 train/val/test split.
2. Cost-optimal threshold tuning on validation set only.
3. Test set remains completely untouched until final evaluation.
4. No class_weight="balanced" on Random Forest to prevent double-correcting with threshold tuning.
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

# ---------------------------------------------------------
# Illustrative Business Cost Assumptions (INR)
# Note: These values are illustrative business parameters for risk modeling
# - Cost per False Positive: Manual merchant review / customer friction cost (₹45)
# - Cost per False Negative: Missed return reverse logistics + depreciation loss (₹260)
# ---------------------------------------------------------
COST_PER_FP = 45.0   # INR (Flagging-friction / review cost)
COST_PER_FN = 260.0  # INR (Missed return cost: reverse shipping + restocking + liquidation)


def load_and_preprocess_data(csv_path: str):
    """Load orders dataset and prepare encoded feature matrices."""
    df = pd.read_csv(csv_path)
    
    # Feature columns specification
    feature_cols = [
        'order_value',
        'category',
        'discount_pct',
        'payment_method',
        'customer_tenure_days',
        'customer_past_orders',
        'customer_past_returns',
        'customer_return_rate',
        'promised_delivery_days',
        'delivery_delay_days',
        'order_hour',
        'is_weekend',
        'gift_wrap'
    ]
    
    # Categorical encoders
    cat_encoder = LabelEncoder()
    pay_encoder = LabelEncoder()
    
    df_encoded = df.copy()
    df_encoded['category'] = cat_encoder.fit_transform(df['category'])
    df_encoded['payment_method'] = pay_encoder.fit_transform(df['payment_method'])
    
    encoders = {
        'category_encoder': cat_encoder,
        'payment_method_encoder': pay_encoder,
        'feature_columns': feature_cols
    }
    
    return df, df_encoded, encoders, feature_cols


def train_pipeline():
    # Base paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    data_path = os.path.join(project_root, 'data', 'orders.csv')
    models_dir = os.path.join(project_root, 'models')
    outputs_dir = os.path.join(project_root, 'outputs')
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)
    
    print("=" * 70)
    print("RETURN-RISK SCORER: MODEL TRAINING & COST TUNING PIPELINE")
    print("=" * 70)
    
    # 1. Load & Preprocess
    df_raw, df_encoded, encoders, feature_cols = load_and_preprocess_data(data_path)
    X = df_encoded[feature_cols]
    y = df_encoded['returned']
    
    # 2. Stratified 60% Train / 20% Val / 20% Test Split
    # Split 60% train and 40% temp (val + test)
    X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
        X, y, df_raw.index, test_size=0.40, stratify=y, random_state=42
    )
    # Split temp into 50% val (20% total) and 50% test (20% total)
    X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
        X_temp, y_temp, idx_temp, test_size=0.50, stratify=y_temp, random_state=42
    )
    
    print(f"Dataset Split (Stratified):")
    print(f"  - Train Set      : {len(X_train):,} rows (Return rate: {y_train.mean()*100:.2f}%)")
    print(f"  - Validation Set : {len(X_val):,} rows (Return rate: {y_val.mean()*100:.2f}%)")
    print(f"  - Test Set       : {len(X_test):,} rows (Return rate: {y_test.mean()*100:.2f}%) [Untouched]")
    print()
    
    # 3. Baseline Model: Logistic Regression with StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train_scaled, y_train)
    lr_test_probs = log_reg.predict_proba(X_test_scaled)[:, 1]
    lr_test_preds = (lr_test_probs >= 0.5).astype(int)
    
    lr_precision = precision_score(y_test, lr_test_preds, zero_division=0)
    lr_recall = recall_score(y_test, lr_test_preds, zero_division=0)
    lr_f1 = f1_score(y_test, lr_test_preds, zero_division=0)
    lr_roc_auc = roc_auc_score(y_test, lr_test_probs)
    lr_pr_auc = average_precision_score(y_test, lr_test_probs)
    lr_cm = confusion_matrix(y_test, lr_test_preds)
    
    # 4. Main Model: Random Forest Classifier
    # NOTE ON CLASS WEIGHTING:
    # We deliberately do NOT set class_weight="balanced" here.
    # When optimizing decisions under an asymmetric business cost matrix (₹45 FP vs ₹260 FN),
    # threshold tuning directly adjusts the operating decision boundary on the empirical posterior probabilities.
    # Applying class_weight="balanced" during tree construction shifts the underlying probability estimates,
    # and subsequent threshold tuning would double-correct for the same class/cost asymmetry,
    # degrading calibration and leading to sub-optimal threshold selection.
    rf = RandomForestClassifier(
        n_estimators=350,
        max_depth=9,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    
    # 5. Cost-Optimal Threshold Tuning on VALIDATION SET ONLY
    val_probs = rf.predict_proba(X_val)[:, 1]
    threshold_candidates = np.linspace(0.01, 0.99, 99)
    
    best_threshold = 0.5
    min_val_cost = float('inf')
    threshold_costs = []
    
    for t in threshold_candidates:
        y_val_pred_t = (val_probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_val, y_val_pred_t).ravel()
        cost_t = (fp * COST_PER_FP) + (fn * COST_PER_FN)
        threshold_costs.append(cost_t)
        if cost_t < min_val_cost:
            min_val_cost = cost_t
            best_threshold = float(t)
            
    print(f"Validation Cost Optimization:")
    print(f"  - Cost Ratio (FN / FP): {COST_PER_FN / COST_PER_FP:.2f}x (₹{COST_PER_FN:.0f} missed-return / ₹{COST_PER_FP:.0f} review)")
    print(f"  - Optimal Decision Threshold on Val: {best_threshold:.4f}")
    print(f"  - Minimum Validation Total Cost    : ₹{min_val_cost:,.2f}")
    print()
    
    # 6. Final Evaluation on Untouched Test Set
    test_probs = rf.predict_proba(X_test)[:, 1]
    
    # RF at Default 0.5 Threshold
    rf_test_preds_default = (test_probs >= 0.5).astype(int)
    tn_def, fp_def, fn_def, tp_def = confusion_matrix(y_test, rf_test_preds_default).ravel()
    cost_rf_default = (fp_def * COST_PER_FP) + (fn_def * COST_PER_FN)
    
    metrics_rf_default = {
        'threshold': 0.5,
        'precision': float(precision_score(y_test, rf_test_preds_default, zero_division=0)),
        'recall': float(recall_score(y_test, rf_test_preds_default, zero_division=0)),
        'f1': float(f1_score(y_test, rf_test_preds_default, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_test, test_probs)),
        'pr_auc': float(average_precision_score(y_test, test_probs)),
        'confusion_matrix': {
            'tn': int(tn_def), 'fp': int(fp_def), 'fn': int(fn_def), 'tp': int(tp_def)
        },
        'total_cost_inr': float(cost_rf_default)
    }
    
    # RF at Cost-Tuned Threshold
    rf_test_preds_tuned = (test_probs >= best_threshold).astype(int)
    tn_tuned, fp_tuned, fn_tuned, tp_tuned = confusion_matrix(y_test, rf_test_preds_tuned).ravel()
    cost_rf_tuned = (fp_tuned * COST_PER_FP) + (fn_tuned * COST_PER_FN)
    
    metrics_rf_tuned = {
        'threshold': float(best_threshold),
        'precision': float(precision_score(y_test, rf_test_preds_tuned, zero_division=0)),
        'recall': float(recall_score(y_test, rf_test_preds_tuned, zero_division=0)),
        'f1': float(f1_score(y_test, rf_test_preds_tuned, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_test, test_probs)),
        'pr_auc': float(average_precision_score(y_test, test_probs)),
        'confusion_matrix': {
            'tn': int(tn_tuned), 'fp': int(fp_tuned), 'fn': int(fn_tuned), 'tp': int(tp_tuned)
        },
        'total_cost_inr': float(cost_rf_tuned)
    }
    
    # Baseline LR metrics
    tn_lr, fp_lr, fn_lr, tp_lr = lr_cm.ravel()
    cost_lr_default = (fp_lr * COST_PER_FP) + (fn_lr * COST_PER_FN)
    metrics_lr_baseline = {
        'threshold': 0.5,
        'precision': float(lr_precision),
        'recall': float(lr_recall),
        'f1': float(lr_f1),
        'roc_auc': float(lr_roc_auc),
        'pr_auc': float(lr_pr_auc),
        'confusion_matrix': {
            'tn': int(tn_lr), 'fp': int(fp_lr), 'fn': int(fn_lr), 'tp': int(tp_lr)
        },
        'total_cost_inr': float(cost_lr_default)
    }
    
    # 7. Four-Strategy Cost Comparison on Test Set
    actual_returns_test = int(y_test.sum())
    actual_non_returns_test = int((y_test == 0).sum())
    
    cost_flag_nothing = actual_returns_test * COST_PER_FN  # FP=0, FN=all returns
    cost_flag_everything = actual_non_returns_test * COST_PER_FP  # FP=all non-returns, FN=0
    
    cost_comparison = {
        'flag_nothing': {
            'description': 'Flag Nothing (Allow all orders unconditionally)',
            'fp': 0,
            'fn': actual_returns_test,
            'tp': 0,
            'tn': actual_non_returns_test,
            'total_cost_inr': float(cost_flag_nothing)
        },
        'flag_everything': {
            'description': 'Flag Everything (Review all orders indiscriminately)',
            'fp': actual_non_returns_test,
            'fn': 0,
            'tp': actual_returns_test,
            'tn': 0,
            'total_cost_inr': float(cost_flag_everything)
        },
        'rf_default_threshold': {
            'description': 'Random Forest at Standard Threshold (0.50)',
            'threshold': 0.5,
            'fp': int(fp_def),
            'fn': int(fn_def),
            'tp': int(tp_def),
            'tn': int(tn_def),
            'total_cost_inr': float(cost_rf_default)
        },
        'rf_cost_tuned_threshold': {
            'description': f'Random Forest at Cost-Tuned Threshold ({best_threshold:.4f})',
            'threshold': float(best_threshold),
            'fp': int(fp_tuned),
            'fn': int(fn_tuned),
            'tp': int(tp_tuned),
            'tn': int(tn_tuned),
            'total_cost_inr': float(cost_rf_tuned)
        }
    }
    
    # Print Test Evaluation Results
    print("=" * 70)
    print("FINAL TEST SET EVALUATION (Untouched Held-Out Data, N = 1,200)")
    print("=" * 70)
    print(f"1. BASELINE: Logistic Regression @ 0.50 Threshold")
    print(f"   ROC-AUC: {lr_roc_auc:.4f} | PR-AUC: {lr_pr_auc:.4f}")
    print(f"   Precision: {lr_precision:.4f} | Recall: {lr_recall:.4f} | F1: {lr_f1:.4f}")
    print(f"   Confusion Matrix: TN={tn_lr}, FP={fp_lr}, FN={fn_lr}, TP={tp_lr}")
    print(f"   Total Business Cost: ₹{cost_lr_default:,.2f}")
    print()
    print(f"2. MAIN MODEL: Random Forest @ Standard 0.50 Threshold")
    print(f"   ROC-AUC: {metrics_rf_default['roc_auc']:.4f} | PR-AUC: {metrics_rf_default['pr_auc']:.4f}")
    print(f"   Precision: {metrics_rf_default['precision']:.4f} | Recall: {metrics_rf_default['recall']:.4f} | F1: {metrics_rf_default['f1']:.4f}")
    print(f"   Confusion Matrix: TN={tn_def}, FP={fp_def}, FN={fn_def}, TP={tp_def}")
    print(f"   Total Business Cost: ₹{cost_rf_default:,.2f}")
    print()
    print(f"3. MAIN MODEL: Random Forest @ Cost-Tuned {best_threshold:.4f} Threshold (RECOMMENDED)")
    print(f"   ROC-AUC: {metrics_rf_tuned['roc_auc']:.4f} | PR-AUC: {metrics_rf_tuned['pr_auc']:.4f}")
    print(f"   Precision: {metrics_rf_tuned['precision']:.4f} | Recall: {metrics_rf_tuned['recall']:.4f} | F1: {metrics_rf_tuned['f1']:.4f}")
    print(f"   Confusion Matrix: TN={tn_tuned}, FP={fp_tuned}, FN={fn_tuned}, TP={tp_tuned}")
    print(f"   Total Business Cost: ₹{cost_rf_tuned:,.2f}")
    print()
    
    print("-" * 70)
    print("FOUR-STRATEGY BUSINESS COST COMPARISON (TEST SET):")
    print("-" * 70)
    print(f"  Strategy 1 [Flag Nothing]         : ₹{cost_flag_nothing:,.2f}")
    print(f"  Strategy 2 [Flag Everything]      : ₹{cost_flag_everything:,.2f}")
    print(f"  Strategy 3 [Model @ 0.50]         : ₹{cost_rf_default:,.2f}")
    print(f"  Strategy 4 [Model @ Tuned {best_threshold:.2f}]   : ₹{cost_rf_tuned:,.2f}")
    
    savings_vs_nothing = ((cost_flag_nothing - cost_rf_tuned) / cost_flag_nothing) * 100
    savings_vs_everything = ((cost_flag_everything - cost_rf_tuned) / cost_flag_everything) * 100
    savings_vs_default = ((cost_rf_default - cost_rf_tuned) / cost_rf_default) * 100
    print(f"  --> Cost Reduction vs 'Flag Nothing'    : {savings_vs_nothing:.2f}%")
    print(f"  --> Cost Reduction vs 'Flag Everything' : {savings_vs_everything:.2f}%")
    print(f"  --> Cost Reduction vs 'Standard 0.50'   : {savings_vs_default:.2f}%")
    print("=" * 70)
    
    # 8. Save Artifacts
    with open(os.path.join(models_dir, 'model.pkl'), 'wb') as f:
        pickle.dump(rf, f)
    
    with open(os.path.join(models_dir, 'encoders.pkl'), 'wb') as f:
        pickle.dump(encoders, f)
        
    with open(os.path.join(models_dir, 'threshold.pkl'), 'wb') as f:
        pickle.dump(best_threshold, f)
        
    metrics_summary = {
        'cost_assumptions': {
            'cost_per_false_positive_inr': COST_PER_FP,
            'cost_per_false_negative_inr': COST_PER_FN,
            'fn_to_fp_cost_ratio': COST_PER_FN / COST_PER_FP
        },
        'dataset_splits': {
            'total_rows': len(df_raw),
            'train_rows': len(X_train),
            'val_rows': len(X_val),
            'test_rows': len(X_test)
        },
        'tuned_threshold': best_threshold,
        'logistic_regression_baseline': metrics_lr_baseline,
        'random_forest_default_threshold': metrics_rf_default,
        'random_forest_cost_tuned': metrics_rf_tuned,
        'cost_comparison': cost_comparison,
        'savings': {
            'vs_flag_nothing_pct': savings_vs_nothing,
            'vs_flag_everything_pct': savings_vs_everything,
            'vs_default_threshold_pct': savings_vs_default
        }
    }
    
    with open(os.path.join(outputs_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics_summary, f, indent=2)
        
    # Save test set dataframe with predictions and ground truth for Streamlit UI
    df_test_full = df_raw.loc[idx_test].copy()
    df_test_full['predicted_prob'] = np.round(test_probs, 4)
    df_test_full['predicted_flag_default'] = rf_test_preds_default
    df_test_full['predicted_flag_tuned'] = rf_test_preds_tuned
    df_test_full['is_false_negative'] = ((df_test_full['returned'] == 1) & (df_test_full['predicted_flag_tuned'] == 0)).astype(int)
    df_test_full['is_false_positive'] = ((df_test_full['returned'] == 0) & (df_test_full['predicted_flag_tuned'] == 1)).astype(int)
    df_test_full.to_csv(os.path.join(outputs_dir, 'test_predictions.csv'), index=False)
    
    # 9. Generate and Save Diagnostic Plots
    
    # Plot 1: Confusion Matrices Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor='#FAFAFA')
    for ax, cm_data, title, cost_val in zip(
        axes,
        [metrics_rf_default['confusion_matrix'], metrics_rf_tuned['confusion_matrix']],
        [f"Standard Threshold (t = 0.50)", f"Cost-Tuned Threshold (t = {best_threshold:.2f})"],
        [cost_rf_default, cost_rf_tuned]
    ):
        matrix = np.array([[cm_data['tn'], cm_data['fp']], [cm_data['fn'], cm_data['tp']]])
        im = ax.imshow(matrix, interpolation='nearest', cmap=plt.cm.Blues)
        ax.set_title(f"{title}\nTotal Cost: ₹{cost_val:,.0f}", fontsize=12, fontweight='bold', pad=12)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Pred: No Return', 'Pred: Return'], fontsize=10)
        ax.set_yticklabels(['Actual: No Return', 'Actual: Return'], fontsize=10)
        
        # Annotate text
        thresh = matrix.max() / 2.0
        labels = [["TN", "FP (Friction)"], ["FN (Missed Loss)", "TP (Protected)"]]
        for i in range(2):
            for j in range(2):
                val = matrix[i, j]
                color = "white" if val > thresh else "black"
                ax.text(j, i, f"{labels[i][j]}\n{val:,}", ha="center", va="center", color=color, fontsize=11, fontweight='semibold')
        ax.set_xlabel('Predicted Action', fontsize=11, fontweight='medium')
        ax.set_ylabel('True Outcome', fontsize=11, fontweight='medium')
        ax.grid(False)
    
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: ROC & Precision-Recall Curves Side-by-Side
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5), facecolor='#FAFAFA')
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, test_probs)
    ax_roc.plot(fpr, tpr, color='#1E88E5', lw=2.5, label=f'Random Forest (AUC = {metrics_rf_tuned["roc_auc"]:.3f})')
    
    # LR ROC
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_test_probs)
    ax_roc.plot(fpr_lr, tpr_lr, color='#757575', lw=1.8, linestyle='--', label=f'Logistic Baseline (AUC = {lr_roc_auc:.3f})')
    ax_roc.plot([0, 1], [0, 1], color='#BDBDBD', linestyle=':', lw=1.5, label='Random Chance')
    
    # Mark tuned operating point
    operating_fpr = fp_tuned / (fp_tuned + tn_tuned)
    operating_tpr = tp_tuned / (tp_tuned + fn_tuned)
    ax_roc.scatter([operating_fpr], [operating_tpr], color='#E53935', s=100, zorder=5, label=f'Tuned Operating Point (t={best_threshold:.2f})')
    
    ax_roc.set_xlim([0.0, 1.0])
    ax_roc.set_ylim([0.0, 1.02])
    ax_roc.set_xlabel('False Positive Rate (Merchant Review Load)', fontsize=11)
    ax_roc.set_ylabel('True Positive Rate (Return Catch Rate)', fontsize=11)
    ax_roc.set_title('Receiver Operating Characteristic (ROC)', fontsize=12, fontweight='bold')
    ax_roc.legend(loc='lower right', frameon=True, facecolor='#FFFFFF', edgecolor='#E0E0E0', fontsize=9)
    ax_roc.grid(True, linestyle='--', alpha=0.5)
    
    # PR Curve
    prec, rec, _ = precision_recall_curve(y_test, test_probs)
    ax_pr.plot(rec, prec, color='#43A047', lw=2.5, label=f'Random Forest (PR-AUC = {metrics_rf_tuned["pr_auc"]:.3f})')
    prec_lr, rec_lr, _ = precision_recall_curve(y_test, lr_test_probs)
    ax_pr.plot(rec_lr, prec_lr, color='#757575', lw=1.8, linestyle='--', label=f'Logistic Baseline (PR-AUC = {lr_pr_auc:.3f})')
    
    # Baseline return rate horizontal line
    baseline_return_rate = y_test.mean()
    ax_pr.axhline(y=baseline_return_rate, color='#BDBDBD', linestyle=':', label=f'Base Rate ({baseline_return_rate:.2f})')
    ax_pr.scatter([metrics_rf_tuned['recall']], [metrics_rf_tuned['precision']], color='#E53935', s=100, zorder=5, label=f'Tuned Operating Point')
    
    ax_pr.set_xlim([0.0, 1.0])
    ax_pr.set_ylim([0.0, 1.02])
    ax_pr.set_xlabel('Recall (Returns Caught / Total Returns)', fontsize=11)
    ax_pr.set_ylabel('Precision (True Returns / Flagged Orders)', fontsize=11)
    ax_pr.set_title('Precision-Recall Curve (PR-AUC)', fontsize=12, fontweight='bold')
    ax_pr.legend(loc='upper right', frameon=True, facecolor='#FFFFFF', edgecolor='#E0E0E0', fontsize=9)
    ax_pr.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'roc_pr_curves.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 3: Feature Importances
    importances = rf.feature_importances_
    indices = np.argsort(importances)
    
    plt.figure(figsize=(9, 6), facecolor='#FAFAFA')
    plt.barh(range(len(indices)), importances[indices], color='#3949AB', align='center', height=0.65)
    plt.yticks(range(len(indices)), [feature_cols[i] for i in indices], fontsize=10)
    plt.xlabel('Gini Feature Importance', fontsize=11, fontweight='medium')
    plt.title('Random Forest Feature Importances', fontsize=12, fontweight='bold', pad=12)
    plt.grid(axis='x', linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(outputs_dir, 'feature_importance.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Artifacts successfully saved to:")
    print(f"  - Models  : {models_dir}")
    print(f"  - Outputs : {outputs_dir}")


if __name__ == '__main__':
    train_pipeline()
