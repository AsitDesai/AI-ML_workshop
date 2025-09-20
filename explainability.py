# Dependencies Installation
# Run these commands in terminal/command prompt
# pip install numpy pandas scikit-learn matplotlib seaborn lime shap plotly

# Comprehensive Explainability Techniques Demonstration

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.datasets import load_breast_cancer

# Explainability Libraries
import lime
import lime.lime_tabular
import shap

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Load Dataset
data = load_breast_cancer()
X, y = data.data, data.target
feature_names = data.feature_names

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale Features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 1. Model-Specific Explanations

# A. Linear Model (Logistic Regression)
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train_scaled, y_train)

# Coefficients Interpretation
plt.figure(figsize=(12, 6))
plt.title('Logistic Regression Coefficients')
plt.bar(feature_names, lr_model.coef_[0])
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# B. Decision Tree
dt_model = DecisionTreeClassifier(max_depth=3, random_state=42)
dt_model.fit(X_train_scaled, y_train)

# Visualize Decision Tree
from sklearn.tree import plot_tree
plt.figure(figsize=(20,10))
plot_tree(dt_model, feature_names=feature_names, 
          class_names=['Malignant', 'Benign'], 
          filled=True)
plt.show()

# C. Random Forest (More Complex Model)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)

# 2. Global Explanations - Feature Importance
plt.figure(figsize=(12, 6))
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.title("Random Forest Feature Importances")
plt.bar(range(X.shape[1]), importances[indices])
plt.xticks(range(X.shape[1]), [feature_names[i] for i in indices], rotation=90)
plt.tight_layout()
plt.show()

# 3. Local Explanations - LIME
# Explaining individual predictions
lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    X_train_scaled, 
    feature_names=feature_names,
    class_names=['Malignant', 'Benign']
)

# Choose a random instance
instance_idx = 10
instance = X_test_scaled[instance_idx]

# Generate LIME explanation
lime_explanation = lime_explainer.explain_instance(
    instance, 
    rf_model.predict_proba, 
    num_features=5
)

# Plot LIME explanation
lime_explanation.save_to_file('lime_explanation.html')
print("LIME Explanation saved to lime_explanation.html")

# 4. SHAP (SHapley Additive exPlanations)
# Global Explanation
shap_explainer = shap.TreeExplainer(rf_model)
shap_values = shap_explainer.shap_values(X_test_scaled)

# Summary Plot
shap.summary_plot(shap_values[1], X_test_scaled, feature_names=feature_names)

# Force Plot for Individual Prediction
try:
    shap.initjs()
    shap.force_plot(
        shap_explainer.expected_value[1], 
        shap_values[1][instance_idx,:], 
        X_test_scaled[instance_idx,:], 
        feature_names=feature_names
    )
except Exception as e:
    print(f"SHAP force plot not available in this environment: {e}")
    # Alternative: Waterfall plot
    try:
        shap.waterfall_plot(shap_explainer.expected_value[1], shap_values[1][instance_idx,:], 
                           X_test_scaled[instance_idx,:], feature_names=feature_names)
    except Exception as e2:
        print(f"SHAP waterfall plot also not available: {e2}")
        print("SHAP local explanations require a compatible environment")

# 5. Partial Dependence Plots
from sklearn.inspection import plot_partial_dependence

# Select top 3 important features
top_features = [feature_names[i] for i in indices[:3]]
fig, ax = plt.subplots(figsize=(12, 4))
plot_partial_dependence(
    rf_model, 
    X_train_scaled, 
    features=top_features, 
    ax=ax
)
plt.tight_layout()
plt.show()

# Bonus: Interactive Plotly Visualization
try:
    import plotly.express as px
    
    # Create interactive feature importance plot
    df_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    fig = px.bar(
        df_importance.head(10), 
        x='feature', 
        y='importance', 
        title='Top 10 Feature Importances'
    )
    fig.show()
except ImportError:
    print("Plotly not available - skipping interactive visualization")
    # Fallback to matplotlib
    plt.figure(figsize=(10, 6))
    plt.bar(range(10), df_importance.head(10)['importance'])
    plt.xticks(range(10), df_importance.head(10)['feature'], rotation=45)
    plt.title('Top 10 Feature Importances')
    plt.tight_layout()
    plt.show()

print("Explainability Techniques Demonstration Complete!")