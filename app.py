import os
import json
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from src.explain import OrderRiskExplainer

# Page configuration
st.set_page_config(
    page_title="Return-Risk Scorer | AI Risk Manager",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for polished, defense-focused AI Risk Manager styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        padding: 24px 30px;
        border-radius: 12px;
        color: white;
        margin-bottom: 24px;
        border: 1px solid #334155;
    }
    .main-title {
        font-size: 28px;
        font-weight: 700;
        margin: 0;
        color: #F8FAFC;
    }
    .main-subtitle {
        font-size: 14px;
        color: #94A3B8;
        margin-top: 6px;
        margin-bottom: 0;
    }
    .badge-defense {
        background-color: #0284C7;
        color: #FFFFFF;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        display: inline-block;
        margin-left: 10px;
    }
    .verdict-flagged {
        background: #FEF2F2;
        border: 2px solid #EF4444;
        border-radius: 10px;
        padding: 18px 22px;
        color: #991B1B;
        font-weight: 700;
        font-size: 20px;
        text-align: center;
        margin: 16px 0;
    }
    .verdict-unflagged {
        background: #F0FDF4;
        border: 2px solid #22C55E;
        border-radius: 10px;
        padding: 18px 22px;
        color: #166534;
        font-weight: 700;
        font-size: 20px;
        text-align: center;
        margin: 16px 0;
    }
    .defense-banner {
        background-color: #EFF6FF;
        border-left: 4px solid #3B82F6;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        font-size: 13px;
        color: #1E40AF;
        margin-bottom: 16px;
    }
    .metric-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .metric-title {
        font-size: 13px;
        font-weight: 500;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-val {
        font-size: 26px;
        font-weight: 700;
        color: #0F172A;
        margin-top: 4px;
    }
    .metric-sub {
        font-size: 12px;
        color: #64748B;
        margin-top: 2px;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        font-weight: 600;
        border-radius: 6px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_all_artifacts():
    """Load model, encoders, threshold, metrics, dataset, and SHAP explainer with caching."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, 'models')
    outputs_dir = os.path.join(base_dir, 'outputs')
    data_dir = os.path.join(base_dir, 'data')
    
    with open(os.path.join(models_dir, 'model.pkl'), 'rb') as f:
        model = pickle.load(f)
        
    with open(os.path.join(models_dir, 'encoders.pkl'), 'rb') as f:
        encoders = pickle.load(f)
        
    with open(os.path.join(models_dir, 'threshold.pkl'), 'rb') as f:
        threshold = float(pickle.load(f))
        
    with open(os.path.join(outputs_dir, 'metrics.json'), 'r') as f:
        metrics = json.load(f)
        
    df_orders = pd.read_csv(os.path.join(data_dir, 'orders.csv'))
    
    test_preds_path = os.path.join(outputs_dir, 'test_predictions.csv')
    df_test = pd.read_csv(test_preds_path) if os.path.exists(test_preds_path) else pd.DataFrame()
    
    explainer = OrderRiskExplainer(
        model_path=os.path.join(models_dir, 'model.pkl'),
        encoders_path=os.path.join(models_dir, 'encoders.pkl')
    )
    
    return {
        'model': model,
        'encoders': encoders,
        'threshold': threshold,
        'metrics': metrics,
        'df_orders': df_orders,
        'df_test': df_test,
        'explainer': explainer,
        'base_dir': base_dir
    }


def render_sidebar():
    st.sidebar.image("https://img.icons8.com/fluency/96/shield.png", width=64)
    st.sidebar.title("Return-Risk Scorer")
    st.sidebar.caption("Razorpay AI Buildathon 2026")
    st.sidebar.markdown("**Track:** AI Risk Manager")
    st.sidebar.markdown("**Mode:** `DEFENSE-ONLY` 🛡️")
    
    st.sidebar.divider()
    st.sidebar.markdown("### 💡 Business Cost Model")
    st.sidebar.markdown("""
    - **False Positive Friction (₹45):** Cost of merchant review or customer check.
    - **False Negative Loss (₹260):** Missed return reverse freight + liquidation loss.
    - **Cost Asymmetry Ratio:** **5.78x**
    """)
    st.sidebar.divider()
    st.sidebar.caption("System surfaces risk scores to merchants for informed review. It never takes autonomous action against customer checkouts.")


def main():
    try:
        artifacts = load_all_artifacts()
    except Exception as e:
        st.error(f"Error loading system artifacts: {e}. Please ensure data/generate_data.py and src/train.py have been executed.")
        return

    threshold = artifacts['threshold']
    metrics = artifacts['metrics']
    df_orders = artifacts['df_orders']
    df_test = artifacts['df_test']
    explainer = artifacts['explainer']
    base_dir = artifacts['base_dir']
    
    # Header Banner
    st.markdown("""
    <div class="main-header">
        <div style="display: flex; align-items: center;">
            <h1 class="main-title">E-Commerce Return-Risk Scorer</h1>
            <span class="badge-defense">DEFENSE-ONLY AI</span>
        </div>
        <p class="main-subtitle">Cost-Optimal Probability Scoring & Transparent SHAP Explainability for Merchant Review</p>
    </div>
    """, unsafe_allow_html=True)
    
    render_sidebar()
    
    # Two Main Tabs
    tab1, tab2 = st.tabs(["🎯 Tab 1 — Score an Order", "📊 Tab 2 — Model Performance & Cost Analysis"])
    
    # ---------------------------------------------------------
    # TAB 1: SCORE AN ORDER
    # ---------------------------------------------------------
    with tab1:
        st.markdown("""
        <div class="defense-banner">
            🛡️ <b>Defense-Only Policy Notice:</b> This engine evaluates return probability to alert merchants of high-friction risk. 
            Flagged orders are presented for merchant review — the customer experience is never modified autonomously.
        </div>
        """, unsafe_allow_html=True)
        
        mode = st.radio(
            "Select Order Input Mode:",
            ["📋 Select a Sample Order from Dataset", "✍️ Manually Configure Order Attributes"],
            horizontal=True
        )
        
        order_dict = {}
        actual_label = None
        selected_order_id = "MANUAL_ORDER"
        
        if mode == "📋 Select a Sample Order from Dataset":
            sample_ids = df_orders['order_id'].tolist()[:100]
            selected_order_id = st.selectbox("Choose Sample Order ID:", sample_ids)
            sample_row = df_orders[df_orders['order_id'] == selected_order_id].iloc[0]
            order_dict = sample_row.to_dict()
            actual_label = int(sample_row['returned'])
            
            with st.expander("🔍 View Raw Features from Dataset", expanded=False):
                st.dataframe(pd.DataFrame([order_dict]), use_container_width=True)
                
        else:
            st.markdown("#### Configure Order Parameters:")
            c1, c2, c3 = st.columns(3)
            
            with c1:
                order_value = st.number_input("Order Value (₹)", min_value=100.0, max_value=50000.0, value=2850.0, step=50.0)
                category = st.selectbox("Category", ['Apparel', 'Footwear', 'Electronics', 'Home', 'Beauty', 'Books', 'Toys'])
                discount_pct = st.slider("Discount (%)", min_value=0.0, max_value=70.0, value=25.0, step=1.0) / 100.0
                payment_method = st.selectbox("Payment Method", ['UPI', 'Card', 'NetBanking', 'COD', 'Wallet'])
                
            with c2:
                customer_tenure_days = st.number_input("Customer Tenure (Days)", min_value=1, max_value=2000, value=180)
                customer_past_orders = st.number_input("Past Orders Count", min_value=1, max_value=100, value=8)
                customer_past_returns = st.number_input("Past Returns Count", min_value=0, max_value=int(customer_past_orders), value=3)
                customer_return_rate = round(customer_past_returns / customer_past_orders, 3)
                st.info(f"Derived Customer Return Rate: **{customer_return_rate*100:.1f}%**")
                
            with c3:
                promised_delivery_days = st.selectbox("Promised Delivery (Days)", [2, 3, 4, 5, 6, 7], index=1)
                delivery_delay_days = st.number_input("Delivery Delay (Days)", min_value=0, max_value=10, value=1)
                order_hour = st.slider("Order Hour (24h)", min_value=0, max_value=23, value=14)
                is_weekend = 1 if st.checkbox("Ordered on Weekend", value=False) else 0
                gift_wrap = 1 if st.checkbox("Gift Wrap Requested", value=False) else 0
                
            order_dict = {
                'order_id': 'CUSTOM_INPUT',
                'order_value': order_value,
                'category': category,
                'discount_pct': discount_pct,
                'payment_method': payment_method,
                'customer_tenure_days': customer_tenure_days,
                'customer_past_orders': customer_past_orders,
                'customer_past_returns': customer_past_returns,
                'customer_return_rate': customer_return_rate,
                'promised_delivery_days': promised_delivery_days,
                'delivery_delay_days': delivery_delay_days,
                'order_hour': order_hour,
                'is_weekend': is_weekend,
                'gift_wrap': gift_wrap
            }
            
        st.divider()
        
        # Scoring & Explainability Execution
        explanation = explainer.explain_order(order_dict, top_k=4)
        prob = explanation['predicted_probability']
        is_flagged = prob >= threshold
        
        # Display Verdict & Score
        v_col1, v_col2 = st.columns([1.2, 2.0])
        
        with v_col1:
            st.markdown("#### 🎯 Risk Evaluation")
            if is_flagged:
                st.markdown("""
                <div class="verdict-flagged">
                    🚨 FLAGGED FOR MERCHANT REVIEW
                    <div style="font-size: 13px; font-weight: normal; margin-top: 6px; color: #7F1D1D;">
                        Decision: Flagged for merchant review based on the cost-optimized risk threshold.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="verdict-unflagged">
                    ✅ NOT FLAGGED (STANDARD ROUTE)
                    <div style="font-size: 13px; font-weight: normal; margin-top: 6px; color: #14532D;">
                        Action: Proceed with standard fulfillment
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
            st.metric(
                label="Predicted Return Probability",
                value=f"{prob * 100:.1f}%",
                delta=f"{(prob - threshold) * 100:+.1f}% vs Cost Threshold ({threshold*100:.1f}%)",
                delta_color="inverse"
            )
            
            if actual_label is not None:
                actual_text = "Returned (1)" if actual_label == 1 else "Retained (0)"
                st.caption(f"Ground Truth Outcome in Dataset: **{actual_text}**")
                
        with v_col2:
            st.markdown("#### 🔍 Top 4 Risk Drivers (SHAP Factor Attribution)")
            top_factors = explanation['top_factors']
            
            # Horizontal Bar Chart for SHAP contributions
            fig, ax = plt.subplots(figsize=(7.5, 3.2), facecolor='#FAFAFA')
            feat_labels = [f"{f['feature']}\n({f['value']})" for f in reversed(top_factors)]
            shap_vals = [f['shap_value'] for f in reversed(top_factors)]
            colors = ['#EF4444' if v > 0 else '#10B981' for v in shap_vals]
            
            bars = ax.barh(feat_labels, shap_vals, color=colors, height=0.55)
            ax.axvline(0, color='#64748B', linestyle='--', linewidth=1)
            ax.set_xlabel('SHAP Impact on Return Probability', fontsize=10, fontweight='medium')
            ax.set_title('Factor Contribution: Red (+Risk) | Green (-Risk)', fontsize=11, fontweight='bold', pad=10)
            ax.grid(axis='x', linestyle=':', alpha=0.6)
            
            for bar, val in zip(bars, shap_vals):
                offset = 0.003 if val >= 0 else -0.003
                align = 'left' if val >= 0 else 'right'
                ax.text(val + offset, bar.get_y() + bar.get_height()/2, f"{val:+.3f}", 
                        va='center', ha=align, fontsize=9, fontweight='semibold', color='#0F172A')
                
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
        # Feature Details Table
        st.markdown("#### Detailed Attribution Table")
        factors_df = pd.DataFrame([
            {
                "Risk Factor": f['feature'],
                "Observed Value": f['value'],
                "SHAP Impact": f['impact'],
                "Effect on Decision": f['direction']
            }
            for f in top_factors
        ])
        st.dataframe(factors_df, use_container_width=True)

    # ---------------------------------------------------------
    # TAB 2: MODEL PERFORMANCE & COST ANALYSIS
    # ---------------------------------------------------------
    with tab2:
        st.markdown("### 📈 Model Evaluation & Asymmetric Business Cost Optimization")
        st.markdown("""
        In e-commerce return prevention, an unflagged return costs **₹260** in reverse logistics, repackaging, and depreciation, 
        whereas reviewing a false positive costs only **₹45** in friction. Traditional 0.50 accuracy thresholds cause heavy financial losses.
        Our model tunes the threshold to the empirical minimum on validation data.
        """)
        
        rf_tuned = metrics['random_forest_cost_tuned']
        rf_default = metrics['random_forest_default_threshold']
        lr_baseline = metrics['logistic_regression_baseline']
        
        # Headline Metrics
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-title">Tuned Decision Threshold</div>
                <div class="metric-val">{:.2f}</div>
                <div class="metric-sub">Val-Optimized Cutoff</div>
            </div>
            """.format(threshold), unsafe_allow_html=True)
        with m2:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-title">Test Recall</div>
                <div class="metric-val">{:.1f}%</div>
                <div class="metric-sub">{}/{} Returns Caught</div>
            </div>
            """.format(rf_tuned['recall']*100, rf_tuned['confusion_matrix']['tp'], rf_tuned['confusion_matrix']['tp']+rf_tuned['confusion_matrix']['fn']), unsafe_allow_html=True)
        with m3:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-title">Test Precision</div>
                <div class="metric-val">{:.1f}%</div>
                <div class="metric-sub">Flagged Order Accuracy</div>
            </div>
            """.format(rf_tuned['precision']*100), unsafe_allow_html=True)
        with m4:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-title">ROC-AUC Score</div>
                <div class="metric-val">{:.3f}</div>
                <div class="metric-sub">Discrimination Power</div>
            </div>
            """.format(rf_tuned['roc_auc']), unsafe_allow_html=True)
        with m5:
            st.markdown("""
            <div class="metric-card">
                <div class="metric-title">PR-AUC Score</div>
                <div class="metric-val">{:.3f}</div>
                <div class="metric-sub">Precision-Recall Area</div>
            </div>
            """.format(rf_tuned['pr_auc']), unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        # Model Comparison Table
        st.markdown("#### 🔬 Comprehensive Model Comparison (Untouched Held-Out Test Set, N = 1,200)")
        comp_data = [
            {
                "Model & Strategy": "Baseline: Logistic Regression",
                "Threshold": f"{lr_baseline['threshold']:.2f}",
                "Precision": f"{lr_baseline['precision']*100:.2f}%",
                "Recall": f"{lr_baseline['recall']*100:.2f}%",
                "F1 Score": f"{lr_baseline['f1']:.4f}",
                "ROC-AUC": f"{lr_baseline['roc_auc']:.4f}",
                "PR-AUC": f"{lr_baseline['pr_auc']:.4f}",
                "Test Total Cost (INR)": f"₹{lr_baseline['total_cost_inr']:,.2f}"
            },
            {
                "Model & Strategy": "Random Forest (Default 0.50)",
                "Threshold": f"{rf_default['threshold']:.2f}",
                "Precision": f"{rf_default['precision']*100:.2f}%",
                "Recall": f"{rf_default['recall']*100:.2f}%",
                "F1 Score": f"{rf_default['f1']:.4f}",
                "ROC-AUC": f"{rf_default['roc_auc']:.4f}",
                "PR-AUC": f"{rf_default['pr_auc']:.4f}",
                "Test Total Cost (INR)": f"₹{rf_default['total_cost_inr']:,.2f}"
            },
            {
                "Model & Strategy": "Random Forest (Cost-Tuned Threshold) ⭐",
                "Threshold": f"{rf_tuned['threshold']:.2f}",
                "Precision": f"{rf_tuned['precision']*100:.2f}%",
                "Recall": f"{rf_tuned['recall']*100:.2f}%",
                "F1 Score": f"{rf_tuned['f1']:.4f}",
                "ROC-AUC": f"{rf_tuned['roc_auc']:.4f}",
                "PR-AUC": f"{rf_tuned['pr_auc']:.4f}",
                "Test Total Cost (INR)": f"₹{rf_tuned['total_cost_inr']:,.2f}"
            }
        ]
        st.dataframe(pd.DataFrame(comp_data), use_container_width=True)
        
        st.divider()
        
        # 4-Strategy Cost Comparison Chart
        st.markdown("#### 💰 Four-Strategy Business Cost Comparison (Test Set)")
        costs = metrics['cost_comparison']
        
        c_labels = [
            "1. Flag Nothing\n(Passive Loss)",
            "2. Flag Everything\n(Naive Friction)",
            "3. Model @ 0.50\n(Standard ML)",
            f"4. Model @ {threshold:.2f}\n(Cost-Optimal)"
        ]
        c_values = [
            costs['flag_nothing']['total_cost_inr'],
            costs['flag_everything']['total_cost_inr'],
            costs['rf_default_threshold']['total_cost_inr'],
            costs['rf_cost_tuned_threshold']['total_cost_inr']
        ]
        c_colors = ['#EF4444', '#F59E0B', '#64748B', '#10B981']
        
        fig_cost, ax_cost = plt.subplots(figsize=(9, 3.8), facecolor='#FAFAFA')
        bars_cost = ax_cost.bar(c_labels, c_values, color=c_colors, width=0.55)
        ax_cost.set_ylabel('Total Cost (INR)', fontsize=11, fontweight='medium')
        ax_cost.set_title('Test Set Cumulative Business Loss by Strategy (Lower is Better)', fontsize=12, fontweight='bold', pad=12)
        ax_cost.grid(axis='y', linestyle='--', alpha=0.6)
        
        for bar, val in zip(bars_cost, c_values):
            ax_cost.text(
                bar.get_x() + bar.get_width()/2,
                bar.get_height() + 1500,
                f"₹{val:,.0f}",
                ha='center', va='bottom', fontsize=10, fontweight='bold', color='#0F172A'
            )
            
        ax_cost.set_ylim(0, max(c_values) * 1.15)
        plt.tight_layout()
        st.pyplot(fig_cost)
        plt.close()
        
        st.info(f"""
        **Key Financial Insights:**
        - Cost Reduction vs **Flag Nothing (Passive)**: **{metrics['savings']['vs_flag_nothing_pct']:.2f}% savings** (Saving ₹{costs['flag_nothing']['total_cost_inr'] - costs['rf_cost_tuned_threshold']['total_cost_inr']:,.2f} on 1,200 orders).
        - Cost Reduction vs **Standard 0.50 Threshold**: **{metrics['savings']['vs_default_threshold_pct']:.2f}% savings**.
        - Cost Reduction vs **Flag Everything (Naive)**: **{metrics['savings']['vs_flag_everything_pct']:.2f}% savings** (protecting merchant friction without unnecessary manual review overhead).
        """)
        
        st.divider()
        
        # Diagnostic Plots Display
        st.markdown("#### 📊 Diagnostic Plots")
        p_col1, p_col2 = st.columns(2)
        
        cm_path = os.path.join(base_dir, 'outputs', 'confusion_matrix.png')
        roc_path = os.path.join(base_dir, 'outputs', 'roc_pr_curves.png')
        fi_path = os.path.join(base_dir, 'outputs', 'feature_importance.png')
        
        with p_col1:
            if os.path.exists(cm_path):
                st.image(cm_path, caption="Confusion Matrix: Standard 0.50 vs Cost-Tuned Operating Threshold", use_container_width=True)
            if os.path.exists(fi_path):
                st.image(fi_path, caption="Random Forest Gini Feature Importances", use_container_width=True)
                
        with p_col2:
            if os.path.exists(roc_path):
                st.image(roc_path, caption="ROC & Precision-Recall Curves with Tuned Operating Point", use_container_width=True)
                
        st.divider()
        
        # Transparent Exception List (False Negatives)
        st.markdown("#### ⚠️ Transparent Exception List (False Negatives Audit)")
        st.markdown("""
        **Deliberate Transparency:** Below are the test orders where the item was actually returned by the customer, 
        but the model score fell below the cost-tuned threshold (missed returns). Displaying these exceptions ensures 
        merchant auditability and enables continuous risk model refinement.
        """)
        
        if not df_test.empty and 'is_false_negative' in df_test.columns:
            fn_df = df_test[df_test['is_false_negative'] == 1].copy()
            st.caption(f"Showing all **{len(fn_df)}** false negatives out of {metrics['dataset_splits']['test_rows']} held-out test orders ({len(fn_df) / metrics['dataset_splits']['test_rows'] * 100:.2f}% exception rate):")
            
            display_cols = [
                'order_id', 'order_value', 'category', 'discount_pct', 'payment_method',
                'customer_return_rate', 'delivery_delay_days', 'predicted_prob', 'returned'
            ]
            st.dataframe(
                fn_df[display_cols].rename(columns={
                    'predicted_prob': 'Predicted Prob',
                    'returned': 'Actual Returned',
                    'discount_pct': 'Discount %',
                    'order_value': 'Value (₹)',
                    'customer_return_rate': 'Cust Return Rate',
                    'delivery_delay_days': 'Delay (Days)'
                }),
                use_container_width=True
            )
        else:
            st.write("No false negatives recorded in test set.")

if __name__ == '__main__':
    main()
