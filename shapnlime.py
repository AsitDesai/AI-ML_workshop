# Comprehensive House Price Prediction Explainability Demonstration

# Import Required Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.datasets import fetch_california_housing

# Explainability Libraries
import shap
import lime
import lime.lime_tabular

# Data Preparation
def prepare_housing_data():
    # Load California Housing Dataset
    housing = fetch_california_housing()
    X, y = housing.data, housing.target
    feature_names = housing.feature_names

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return (X_train_scaled, X_test_scaled, 
            y_train, y_test, 
            feature_names)

# Train Random Forest Model
def train_random_forest_model(X_train, y_train):
    rf_model = RandomForestRegressor(
        n_estimators=100, 
        random_state=42
    )
    rf_model.fit(X_train, y_train)
    return rf_model

# SHAP Explanation
def shap_explanation(model, X_train, X_test, feature_names):
    # Create SHAP Explainer
    explainer = shap.TreeExplainer(model)
    
    # Compute SHAP values
    shap_values = explainer.shap_values(X_test)
    
    # Global Explanation - Summary Plot
    plt.figure(figsize=(12, 8))
    shap.summary_plot(shap_values, X_test, feature_names=feature_names)
    plt.title('SHAP Global Feature Importance')
    plt.tight_layout()
    plt.show()
    
    # Local Explanation - Force Plot for a single instance
    plt.figure(figsize=(12, 3))
    shap.force_plot(
        explainer.expected_value, 
        shap_values[0,:], 
        X_test[0,:], 
        feature_names=feature_names
    )
    plt.title('SHAP Local Explanation for First Instance')
    plt.tight_layout()
    plt.show()
    
    # Dependence Plot for most important feature
    try:
        plt.figure(figsize=(10, 6))
        shap.dependence_plot(
            shap.approximate_interactions(
                feature_names[0], 
                shap_values, 
                X_test
            )[0],
            X_test,
            shap_values,
            feature_names=feature_names
        )
        plt.title(f'SHAP Dependence Plot for {feature_names[0]}')
        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"SHAP dependence plot not available: {e}")
        # Alternative: Simple feature importance plot
        plt.figure(figsize=(10, 6))
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        plt.bar(range(len(feature_names)), importances[indices])
        plt.xticks(range(len(feature_names)), [feature_names[i] for i in indices], rotation=45)
        plt.title('Feature Importance (Alternative)')
        plt.tight_layout()
        plt.show()

# LIME Explanation
def lime_explanation(model, X_train, X_test, feature_names):
    try:
        # Create LIME Explainer
        explainer = lime.lime_tabular.LimeTabularExplainer(
            X_train, 
            feature_names=feature_names,
            verbose=True,
            mode='regression'
        )
        
        # Select a few instances to explain
        instances_to_explain = [0, 1, 2]
        
        for idx in instances_to_explain:
            # Generate explanation for specific instance
            explanation = explainer.explain_instance(
                X_test[idx], 
                model.predict, 
                num_features=len(feature_names)
            )
            
            # Plot LIME explanation
            plt.figure(figsize=(10, 6))
            explanation.as_pyplot_figure()
            plt.title(f'LIME Local Explanation for Instance {idx}')
            plt.tight_layout()
            plt.show()
            
            # Print textual explanation
            print(f"\nLIME Explanation for Instance {idx}:")
            print(explanation.available_labels())
            
            # Get explanation details
            exp_details = explanation.as_list()
            print("\nFeature Contributions:")
            for feature, contribution in exp_details:
                print(f"{feature}: {contribution}")
    except Exception as e:
        print(f"LIME explanations not available: {e}")
        print("LIME requires additional dependencies and may not work in all environments")

# Feature Importance Comparison
def feature_importance_comparison(model, feature_names):
    # Extract feature importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Plot feature importances
    plt.figure(figsize=(10, 6))
    plt.title("Feature Importances in Random Forest Model")
    plt.bar(range(len(feature_names)), importances[indices])
    plt.xticks(range(len(feature_names)), 
               [feature_names[i] for i in indices], 
               rotation=45)
    plt.tight_layout()
    plt.show()

# Main Execution
def main():
    # Prepare data
    X_train, X_test, y_train, y_test, feature_names = prepare_housing_data()
    
    # Train model
    rf_model = train_random_forest_model(X_train, y_train)
    
    # Model Performance
    print("Model Performance:")
    print(f"R-squared Score: {rf_model.score(X_test, y_test):.4f}")
    
    # Feature Importance
    feature_importance_comparison(rf_model, feature_names)
    
    # SHAP Explanation
    print("\n--- SHAP Explanations ---")
    shap_explanation(rf_model, X_train, X_test, feature_names)
    
    # LIME Explanation
    print("\n--- LIME Explanations ---")
    lime_explanation(rf_model, X_train, X_test, feature_names)

# Run the main function
if __name__ == "__main__":
    main()