# Retail Store Sales Prediction Using Machine Learning

Academic BCA project by Ajinkya Sarode and Krushna Shiware.

## Features
- Upload a retail sales CSV and preview records.
- Select the date and sales/target columns.
- Validate and clean dates, numeric sales, missing target values and duplicate rows.
- View data-quality summary and sales trend.
- Train and compare Linear Regression and Random Forest regression models.
- Evaluate with chronological hold-out MAE, RMSE and R².
- Generate an estimate for a selected forecast date and feature values.
- Export cleaned data, model metrics and prediction as CSV.

## Technology
Python, Streamlit, Pandas, NumPy, Scikit-learn, Matplotlib.

## Run locally
1. Install Python 3.9 or newer.
2. Open a terminal in this project folder.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Start the app:
   ```bash
   streamlit run app.py
   ```
5. Open the local URL shown in the terminal (usually http://localhost:8501).

## CSV format
At minimum, provide a date column and a numeric sales column. Optional fields such as store_id, product_id, category, quantity, unit_price, discount and promotion can improve predictions.

A sample file is included as `sample_sales.csv`.

## Publish on GitHub and deploy
1. Create a new public GitHub repository, for example `retail-store-sales-prediction`.
2. Upload all files from this folder to the repository (do not upload private/customer sales data).
3. Open Streamlit Community Cloud: https://share.streamlit.io/
4. Connect GitHub, select the repository and branch `main`.
5. Set the main file path to `app.py`, then deploy.
6. Streamlit will provide the public website URL after a successful deployment.

## Important notes
- The model uses a chronological 80/20 split to avoid training on later records and evaluating on earlier records.
- Model scores are measured on held-out historical records; they are not a guarantee of future accuracy.
- This is an academic prototype. External events, supply disruption, competitor actions and other absent factors may affect actual sales.
- The app uses CSV upload and in-memory session state; it does not include user accounts or a database, matching the current synopsis scope.
