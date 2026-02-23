import pandas as pd
import numpy as np
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
from sklearn.inspection import PartialDependenceDisplay
import shap
import matplotlib.pyplot as plt
import os

os.makedirs('src/plots', exist_ok=True)

def train_model(data_path):
    df = pd.read_csv(data_path)
    print(f"Dataset loaded: {len(df)} rows, {df.shape[1]} columns")

    # ── Features & Target ──────────────────────────────────────────────────────
    X = df.drop('price', axis=1)
    y = df['price']
    cat_features = ['make_clean', 'model_clean', 'transmission', 'fuel', 'location']

    # ── 3-Way Split: 70% train | 15% val | 15% test ───────────────────────────
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42)
    # 0.1765 of 85% ≈ 15% of total

    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    X_test.to_csv('data/test_features.csv', index=False)
    y_test.to_csv('data/test_target.csv', index=False)
    X_val.to_csv('data/val_features.csv', index=False)
    y_val.to_csv('data/val_target.csv', index=False)

    # ── CatBoost Model ─────────────────────────────────────────────────────────
    model = CatBoostRegressor(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3,
        loss_function='MAE',
        eval_metric='MAE',
        early_stopping_rounds=50,
        verbose=100,
        random_seed=42
    )

    model.fit(
        X_train, y_train,
        cat_features=cat_features,
        eval_set=(X_val, y_val),
        use_best_model=True
    )

    # ── Evaluation Metrics ─────────────────────────────────────────────────────
    def evaluate(name, X_set, y_set):
        preds = model.predict(X_set)
        mae   = mean_absolute_error(y_set, preds)
        rmse  = np.sqrt(mean_squared_error(y_set, preds))
        r2    = r2_score(y_set, preds)
        mape  = np.mean(np.abs((y_set - preds) / y_set.replace(0, np.nan))) * 100
        print(f"\n{'─'*40}")
        print(f"  {name} Performance")
        print(f"{'─'*40}")
        print(f"  MAE  : Rs. {mae:>15,.2f}")
        print(f"  RMSE : Rs. {rmse:>15,.2f}")
        print(f"  MAPE : {mape:>8.2f}%")
        print(f"  R²   : {r2:>10.4f}")
        return preds, mae, rmse, r2, mape

    val_preds,  *val_metrics  = evaluate("Validation", X_val, y_val)
    test_preds, *test_metrics = evaluate("Test",       X_test, y_test)

    # ── Plot 1: Actual vs Predicted ────────────────────────────────────────────
    plt.figure(figsize=(10, 6))
    plt.scatter(y_test, test_preds, alpha=0.4, edgecolors='k', linewidths=0.3)
    lims = [min(y_test.min(), test_preds.min()), max(y_test.max(), test_preds.max())]
    plt.plot(lims, lims, 'r--', lw=2, label='Perfect prediction')
    plt.xlabel('Actual Price (Rs.)')
    plt.ylabel('Predicted Price (Rs.)')
    plt.title('Actual vs Predicted Car Prices')
    plt.legend()
    plt.tight_layout()
    plt.savefig('src/plots/residual_plot.png', dpi=150)
    plt.close()
    print("\nSaved: residual_plot.png")

    # ── Plot 2: Residual Distribution ──────────────────────────────────────────
    residuals = y_test.values - test_preds
    plt.figure(figsize=(10, 5))
    plt.hist(residuals, bins=40, color='steelblue', edgecolor='white')
    plt.axvline(0, color='red', linestyle='--')
    plt.xlabel('Residual (Actual - Predicted)')
    plt.ylabel('Count')
    plt.title('Residual Distribution')
    plt.tight_layout()
    plt.savefig('src/plots/residual_distribution.png', dpi=150)
    plt.close()
    print("Saved: residual_distribution.png")

    # ── Save Model ─────────────────────────────────────────────────────────────
    model.save_model('src/catboost_model.cbm')
    print("Saved: catboost_model.cbm")

    # ── Plot 3: CatBoost Feature Importance ───────────────────────────────────
    feat_imp = pd.Series(model.get_feature_importance(), index=X_train.columns).sort_values()
    plt.figure(figsize=(10, 6))
    feat_imp.plot(kind='barh', color='teal')
    plt.xlabel('Feature Importance Score')
    plt.title('CatBoost Feature Importance')
    plt.tight_layout()
    plt.savefig('src/plots/feature_importance.png', dpi=150)
    plt.close()
    print("Saved: feature_importance.png")

    # ── Plot 4: SHAP Summary ───────────────────────────────────────────────────
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.tight_layout()
    plt.savefig('src/plots/shap_summary.png', dpi=150)
    plt.close()
    print("Saved: shap_summary.png")

    # ── Plot 5: SHAP Bar (mean |SHAP|) ────────────────────────────────────────
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, plot_type='bar', show=False)
    plt.tight_layout()
    plt.savefig('src/plots/shap_bar.png', dpi=150)
    plt.close()
    print("Saved: shap_bar.png")

    # ── Plot 6: Partial Dependence Plots ──────────────────────────────────────
    # Use numeric features for PDP
    numeric_feats = ['year', 'mileage', 'engine']
    feature_cols  = list(X_train.columns)
    pdp_indices   = [feature_cols.index(f) for f in numeric_feats if f in feature_cols]

    if pdp_indices:
        fig, axes = plt.subplots(1, len(pdp_indices), figsize=(5 * len(pdp_indices), 5))
        if len(pdp_indices) == 1:
            axes = [axes]
        PartialDependenceDisplay.from_estimator(
            model, X_train, pdp_indices,
            feature_names=feature_cols,
            ax=axes, kind='average'
        )
        plt.suptitle('Partial Dependence Plots', fontsize=14)
        plt.tight_layout()
        plt.savefig('src/plots/partial_dependence.png', dpi=150)
        plt.close()
        print("Saved: partial_dependence.png")

    print("\nAll training artefacts saved to src/plots/")
    return model, explainer

if __name__ == "__main__":
    train_model('data/processed_listings.csv')
