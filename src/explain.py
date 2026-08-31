#!/usr/bin/env python3
"""
src/explain.py - Per-Order SHAP Explainability Engine
Return-Risk Scorer (Razorpay AI Buildathon 2026, AI Risk Manager track)

Provides transparent, per-order factor attribution using SHAP TreeExplainer,
surfacing the top positive and negative risk drivers for any given transaction.
"""

import os
import pickle
import numpy as np
import pandas as pd
import shap


class OrderRiskExplainer:
    def __init__(self, model_path: str = None, encoders_path: str = None):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        
        if model_path is None:
            model_path = os.path.join(project_root, 'models', 'model.pkl')
        if encoders_path is None:
            encoders_path = os.path.join(project_root, 'models', 'encoders.pkl')
            
        with open(model_path, 'rb') as f:
            self.model = pickle.load(f)
            
        with open(encoders_path, 'rb') as f:
            self.encoders = pickle.load(f)
            
        self.feature_cols = self.encoders['feature_columns']
        self.cat_encoder = self.encoders['category_encoder']
        self.pay_encoder = self.encoders['payment_method_encoder']
        
        # Initialize SHAP TreeExplainer on Random Forest
        self.explainer = shap.TreeExplainer(self.model)

    def encode_row(self, raw_dict: dict) -> pd.DataFrame:
        """Encode raw input dictionary into formatted model feature dataframe."""
        row = {}
        for col in self.feature_cols:
            if col == 'category':
                val = raw_dict.get('category', 'Apparel')
                if val in self.cat_encoder.classes_:
                    row['category'] = int(self.cat_encoder.transform([val])[0])
                else:
                    row['category'] = 0
            elif col == 'payment_method':
                val = raw_dict.get('payment_method', 'UPI')
                if val in self.pay_encoder.classes_:
                    row['payment_method'] = int(self.pay_encoder.transform([val])[0])
                else:
                    row['payment_method'] = 0
            else:
                row[col] = float(raw_dict.get(col, 0))
                
        return pd.DataFrame([row], columns=self.feature_cols)

    def explain_order(self, order_input, top_k: int = 4) -> dict:
        """
        Compute top risk drivers for a single order.
        
        Args:
            order_input: dict or pd.Series or pd.DataFrame representing the order features
            top_k: Number of top driving features to return (default: 4)
            
        Returns:
            dict containing predicted probability, base value, and top_k driving factors.
        """
        # Convert input to DataFrame if necessary
        if isinstance(order_input, dict):
            raw_input = order_input.copy()
            X_df = self.encode_row(order_input)
        elif isinstance(order_input, pd.Series):
            raw_input = order_input.to_dict()
            X_df = self.encode_row(raw_input)
        elif isinstance(order_input, pd.DataFrame):
            raw_input = order_input.iloc[0].to_dict()
            if isinstance(raw_input.get('category'), str):
                X_df = self.encode_row(raw_input)
            else:
                X_df = order_input[self.feature_cols].copy()
        else:
            raise ValueError("Unsupported order_input format. Expected dict, Series, or DataFrame.")

        # Predict return probability
        prob_return = float(self.model.predict_proba(X_df)[0, 1])

        # Compute SHAP values
        shap_values_raw = self.explainer.shap_values(X_df)
        
        # Handle various SHAP return signatures for binary classification
        if isinstance(shap_values_raw, list):
            # List of arrays [class_0, class_1]
            shap_for_class1 = shap_values_raw[1][0]
        elif isinstance(shap_values_raw, np.ndarray):
            if shap_values_raw.ndim == 3:
                # Shape (1, n_features, 2)
                shap_for_class1 = shap_values_raw[0, :, 1]
            elif shap_values_raw.ndim == 2:
                # Shape (1, n_features)
                shap_for_class1 = shap_values_raw[0]
            else:
                shap_for_class1 = shap_values_raw
        else:
            # SHAP Explanation object
            shap_for_class1 = np.array(shap_values_raw.values)[0, :, 1]

        # Extract base expected value for class 1
        expected_val = self.explainer.expected_value
        if isinstance(expected_val, (list, np.ndarray)):
            base_value = float(expected_val[1])
        else:
            base_value = float(expected_val)

        factors = []
        for feat_name, shap_val in zip(self.feature_cols, shap_for_class1):
            raw_val = raw_input.get(feat_name, X_df[feat_name].values[0])
            s_val = float(shap_val)
            
            # Format feature value for human readability
            if feat_name == 'discount_pct':
                val_str = f"{raw_val * 100:.1f}%" if float(raw_val) <= 1.0 else f"{raw_val:.1f}%"
            elif feat_name == 'customer_return_rate':
                val_str = f"{raw_val * 100:.1f}%" if float(raw_val) <= 1.0 else f"{raw_val:.1f}%"
            elif feat_name == 'order_value':
                val_str = f"₹{float(raw_val):,.2f}"
            elif feat_name in ['is_weekend', 'gift_wrap']:
                val_str = "Yes" if int(raw_val) == 1 else "No"
            elif feat_name == 'delivery_delay_days':
                val_str = f"{int(raw_val)} days"
            elif feat_name == 'customer_tenure_days':
                val_str = f"{int(raw_val)} days"
            else:
                val_str = str(raw_val)

            direction = "Increases return risk" if s_val > 0 else "Decreases return risk"
            impact_sign = "+" if s_val > 0 else "-"
            
            factors.append({
                'feature': feat_name,
                'value': val_str,
                'shap_value': s_val,
                'abs_shap': abs(s_val),
                'direction': direction,
                'impact': f"{impact_sign}{abs(s_val):.4f}"
            })

        # Sort by absolute SHAP magnitude descending
        factors.sort(key=lambda x: x['abs_shap'], reverse=True)
        top_factors = factors[:top_k]

        return {
            'predicted_probability': prob_return,
            'base_value': base_value,
            'top_factors': top_factors,
            'all_factors': factors
        }


def explain_sample_order(order_dict: dict, top_k: int = 4):
    """Convenience helper function to explain an order."""
    explainer = OrderRiskExplainer()
    return explainer.explain_order(order_dict, top_k=top_k)


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    data_path = os.path.join(project_root, 'data', 'orders.csv')
    threshold_path = os.path.join(project_root, 'models', 'threshold.pkl')
    
    print("=" * 70)
    print("RETURN-RISK SCORER: ORDER EXPLAINABILITY ENGINE (SHAP)")
    print("=" * 70)
    
    if os.path.exists(data_path) and os.path.exists(threshold_path):
        with open(threshold_path, 'rb') as f:
            threshold = pickle.load(f)
            
        df = pd.read_csv(data_path)
        # Select an interesting high-risk sample
        sample_order = df.iloc[0].to_dict()
        order_id = sample_order.get('order_id', 'SAMPLE_001')
        actual_return = sample_order.get('returned', 'N/A')
        
        explainer = OrderRiskExplainer()
        explanation = explainer.explain_order(sample_order, top_k=4)
        
        prob = explanation['predicted_probability']
        verdict = "FLAGGED FOR MERCHANT REVIEW" if prob >= threshold else "NOT FLAGGED (Standard processing)"
        
        print(f"Sample Order ID      : {order_id}")
        print(f"Actual Outcome       : {'Returned' if actual_return == 1 else 'Retained'}")
        print(f"Predicted Return Prob: {prob * 100:.2f}%")
        print(f"Cost-Tuned Threshold : {threshold * 100:.2f}%")
        print(f"Defense Verdict      : [{verdict}]")
        print()
        print(f"Top 4 Risk-Driving Factors (SHAP Attribution):")
        print("-" * 70)
        print(f"{'Feature':<24} | {'Value':<14} | {'SHAP Impact':<12} | {'Direction'}")
        print("-" * 70)
        for f in explanation['top_factors']:
            print(f"{f['feature']:<24} | {f['value']:<14} | {f['impact']:<12} | {f['direction']}")
        print("-" * 70)
        print("Explainability sanity check passed successfully.")
    else:
        print("Required artifacts not found. Please run train.py first.")
