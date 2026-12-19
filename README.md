# FoodWise AI — Complete Colab Project

## Dataset path

Upload the dataset as:

`/content/Global Food Wastage Dataset.zip`

The loader searches inside the ZIP for CSV, Excel or JSON tables and selects the
file whose schema most closely matches country, year, food category, waste,
economic loss and per-capita indicators.

## Important methodological distinction

The source dataset is global and covers 2018–2024. It does not normally contain
detailed restaurant-operational fields. The notebook therefore uses:

1. **The uploaded global dataset** for descriptive international analysis.
2. **A clearly labelled UK restaurant simulation** for the restaurant prediction,
   explainability and dashboard prototype described in Chapter 3.

This follows the dissertation's stated dataset strategy. Simulated restaurant
results are prototype evidence and must not be described as observed restaurant findings.

## Running in Colab

1. Upload `FoodWise_AI_Complete_Colab_Project.ipynb` to Google Colab.
2. Upload the dataset ZIP to `/content/`.
3. Select **Runtime → Run all**.
4. Wait for all models and reports to finish.
5. Use the final cell to launch the Gradio interface.

## Models

### Regression
- Dummy Mean baseline
- Linear Regression
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor
- Support Vector Regression
- MLP Neural Network

### Classification
- Dummy Majority baseline
- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier
- XGBoost Classifier
- Support Vector Machine
- MLP Neural Network

## Main outputs created in Colab

The project writes files to `/content/foodwise_ai_outputs` and creates:

`/content/foodwise_ai_complete_outputs.zip`

Outputs include:

- global standardised dataset;
- global annual, country and category summaries;
- UK restaurant simulation and data dictionary;
- regression and classification model comparisons;
- confusion matrix and class report;
- actual-versus-predicted and residual plots;
- global importance, SHAP and LIME outputs;
- sustainability scenario table;
- test predictions;
- `smart_food_waste_results.xlsx`;
- `automatic_results_summary.txt`;
- `chapter4_results_template.md`;
- saved model bundle;
- Gradio batch prediction exports.

## Fast testing

Set `FAST_MODE = True` near the beginning of the notebook to reduce training time.
Return it to `False` for the dissertation experiment.