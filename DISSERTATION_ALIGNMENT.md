# Dissertation Methodology Alignment

| Dissertation requirement | Project implementation |
|---|---|
| Global food-waste secondary data | Schema-adaptive global ZIP loader |
| UK restaurant focus | Explicit UK restaurant operational simulation |
| Missing values and duplicates | Automated audit, imputation and duplicate removal |
| Categorical encoding | One-hot encoding in a scikit-learn pipeline |
| Numerical scaling | Median imputation and standard scaling |
| Feature engineering | Sell-through, demand gap, stock-to-sales, preparation ratio, seasonality and cost features |
| Regression target | Predicted food-waste quantity in kilograms |
| Classification target | Low, medium and high waste risk |
| Linear and logistic baselines | Included |
| Random Forest | Included for regression and classification |
| Gradient Boosting/XGBoost | Included for both prediction tasks |
| Support Vector Machine | SVR and SVC included |
| Neural-network extension | MLP regression and classification included |
| Time structure | Chronological 70:15:15 split |
| Regression evaluation | MAE, RMSE and R² |
| Classification evaluation | Accuracy, precision, recall, F1, confusion matrix and ROC-AUC |
| Explainable AI | Global importance, SHAP, LIME and local model sensitivity |
| Waste-reduction percentage | Risk-based scenario analysis |
| Recommendations | Portion, preparation, inventory, weather and monitoring actions |
| Dashboard | Styled Gradio single-record, batch and analytics interface |
| Dissertation outputs | Excel workbook, PNG figures, CSV tables, summary and Chapter 4 template |

## Research-question mapping

- **RQ1:** Use global and simulated restaurant descriptive analysis to discuss main waste patterns and operational causes.
- **RQ2:** Explain the benefits of automated monitoring, engineered indicators, model predictions, XAI and dashboard actions.
- **RQ3:** Compare all regression and classification models using validation and test metrics.
- **RQ4:** Evaluate the Gradio application, batch scoring, local drivers and recommendation scenario as decision support.

## Reporting caution

The global dataset and restaurant simulation serve different purposes. Never combine them
as though both are observed UK restaurant records. Clearly label simulation-based results.