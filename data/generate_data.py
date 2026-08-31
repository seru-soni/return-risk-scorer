#!/usr/bin/env python3
"""
generate_data.py - Synthetic e-commerce order dataset generator for Return-Risk Scorer.
Generates 6,000 realistic e-commerce orders with realistic non-linear return signals.
Target return rate: ~35-40%
Target model ROC-AUC: ~0.70-0.80
"""

import os
import numpy as np
import pandas as pd

def generate_dataset(num_orders: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic e-commerce order dataset with reproducible latent return risk."""
    np.random.seed(seed)
    
    order_ids = [f"ORD_{i+1:05d}" for i in range(num_orders)]
    
    # 7 Product Categories
    categories = ['Apparel', 'Footwear', 'Electronics', 'Home', 'Beauty', 'Books', 'Toys']
    category_weights = [0.28, 0.18, 0.15, 0.14, 0.10, 0.08, 0.07]
    order_categories = np.random.choice(categories, size=num_orders, p=category_weights)
    
    # Size-sensitive indicator: Apparel and Footwear have significantly higher sizing fit issues
    is_size_sensitive = np.isin(order_categories, ['Apparel', 'Footwear']).astype(int)
    
    # Order values conditioned somewhat on category
    base_order_value = np.random.exponential(scale=1800, size=num_orders) + 300
    category_val_multiplier = np.array([
        1.2 if c == 'Apparel' else 
        1.4 if c == 'Footwear' else 
        2.5 if c == 'Electronics' else 
        1.6 if c == 'Home' else 
        0.8 if c == 'Beauty' else 
        0.5 if c == 'Books' else 0.7 
        for c in order_categories
    ])
    order_values = np.round(np.clip(base_order_value * category_val_multiplier, 250, 18000), 2)
    
    # Discount percentage: 0% to 70% (beta distribution skewed toward lower discounts with occasional clearance spikes)
    discount_pct = np.round(np.clip(np.random.beta(a=1.5, b=3.5, size=num_orders) * 0.70, 0.0, 0.70), 3)
    
    # 5 Payment Methods
    payment_methods = ['UPI', 'Card', 'NetBanking', 'COD', 'Wallet']
    payment_weights = [0.42, 0.23, 0.10, 0.20, 0.05]
    order_payments = np.random.choice(payment_methods, size=num_orders, p=payment_weights)
    
    # Customer historical behavior
    customer_tenure_days = np.random.randint(1, 1200, size=num_orders)
    customer_past_orders = np.random.geometric(p=0.15, size=num_orders)
    customer_past_orders = np.clip(customer_past_orders, 1, 45)
    
    # Customer baseline return affinity
    customer_latent_return_tendency = np.random.beta(a=1.8, b=3.2, size=num_orders)
    customer_past_returns = np.random.binomial(customer_past_orders, customer_latent_return_tendency)
    customer_return_rate = np.round(customer_past_returns / customer_past_orders, 3)
    
    # Delivery parameters
    promised_delivery_days = np.random.choice([2, 3, 4, 5, 6, 7], size=num_orders, p=[0.20, 0.35, 0.25, 0.10, 0.06, 0.04])
    
    # Delivery delay: 0 days for on-time, 1-6 days for delays
    delay_prob = 0.28
    has_delay = np.random.rand(num_orders) < delay_prob
    delivery_delay_days = np.where(has_delay, np.random.choice([1, 2, 3, 4, 5, 6], size=num_orders, p=[0.45, 0.25, 0.15, 0.08, 0.05, 0.02]), 0)
    
    # Temporal and order features
    hour_weights = np.array([
        0.01, 0.01, 0.01, 0.01, 0.01, 0.01, # 00-05
        0.02, 0.03, 0.05, 0.06, 0.07, 0.07, # 06-11
        0.06, 0.06, 0.06, 0.05, 0.06, 0.07, # 12-17
        0.08, 0.07, 0.06, 0.04, 0.02, 0.01  # 18-23
    ])
    hour_weights = hour_weights / hour_weights.sum()
    order_hour = np.random.choice(24, size=num_orders, p=hour_weights)
    is_weekend = np.random.choice([0, 1], size=num_orders, p=[0.70, 0.30])
    gift_wrap = np.random.choice([0, 1], size=num_orders, p=[0.88, 0.12])
    
    # --- Hidden Logistic Return Probability Computation ---
    # Weighted latent linear combination:
    # 1. Base logit
    # 2. Customer historical return rate (strongest driver)
    # 3. Size-sensitive category (+risk)
    # 4. Discount depth (+risk: high discount promotes impulse buy / remorse)
    # 5. Payment method (COD +risk, UPI -risk)
    # 6. Delivery delay (+risk: customer frustration / alternate purchase)
    # 7. Order value (mild positive effect for high ticket impulse)
    # 8. Gift wrap (mild positive effect)
    # 9. Gaussian noise (calibrated for 0.72-0.78 ROC-AUC)
    
    beta_0 = -2.18
    beta_return_rate = 2.45      # Strongest signal
    beta_size_cat = 0.65         # Apparel & Footwear fit issues
    beta_discount = 1.05         # Higher discount -> higher return risk
    beta_cod = 0.55              # COD friction / remorse
    beta_upi = -0.35             # UPI upfront commitment
    beta_delay = 0.18            # Per day of delivery delay
    beta_order_val = 0.00003     # Mild ticket size effect
    beta_gift = 0.15             # Mild gift mis-sizing / preference risk
    
    cod_indicator = (order_payments == 'COD').astype(int)
    upi_indicator = (order_payments == 'UPI').astype(int)
    
    latent_score = (
        beta_0 +
        beta_return_rate * customer_return_rate +
        beta_size_cat * is_size_sensitive +
        beta_discount * discount_pct +
        beta_cod * cod_indicator +
        beta_upi * upi_indicator +
        beta_delay * delivery_delay_days +
        beta_order_val * order_values +
        beta_gift * gift_wrap
    )
    
    # Add calibrated Gaussian noise to prevent perfect separability (ROC-AUC ~0.72-0.78)
    noise = np.random.normal(loc=0.0, scale=0.80, size=num_orders)
    latent_score_noisy = latent_score + noise
    
    # Logistic sigmoid
    prob_return = 1.0 / (1.0 + np.exp(-latent_score_noisy))
    
    # Binary return outcome
    returned = (np.random.rand(num_orders) < prob_return).astype(int)
    
    df = pd.DataFrame({
        'order_id': order_ids,
        'order_value': order_values,
        'category': order_categories,
        'discount_pct': discount_pct,
        'payment_method': order_payments,
        'customer_tenure_days': customer_tenure_days,
        'customer_past_orders': customer_past_orders,
        'customer_past_returns': customer_past_returns,
        'customer_return_rate': customer_return_rate,
        'promised_delivery_days': promised_delivery_days,
        'delivery_delay_days': delivery_delay_days,
        'order_hour': order_hour,
        'is_weekend': is_weekend,
        'gift_wrap': gift_wrap,
        'returned': returned
    })
    
    return df

if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, 'orders.csv')
    
    df = generate_dataset(num_orders=6000, seed=42)
    df.to_csv(output_path, index=False)
    
    return_rate = df['returned'].mean() * 100
    print(f"Generated synthetic orders dataset successfully.")
    print(f"File location : {output_path}")
    print(f"Total rows    : {len(df):,}")
    print(f"Return count  : {df['returned'].sum():,} ({return_rate:.2f}%)")
    print(f"Non-returns   : {(df['returned'] == 0).sum():,} ({100 - return_rate:.2f}%)")
