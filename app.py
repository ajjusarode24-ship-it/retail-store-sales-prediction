
import io
import warnings
from datetime import date
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="RetailForecast | Sales Prediction", page_icon="📈", layout="wide")

st.markdown("""
<style>
  .stApp { background: #f5f7fb; }
  [data-testid="stSidebar"] { background: #101d35; }
  [data-testid="stSidebar"] * { color: #eef4ff !important; }
  .hero { padding: 1.6rem 1.8rem; border-radius: 18px; color: white;
          background: linear-gradient(115deg,#12213d,#2456a6); margin-bottom: 1.2rem; }
  .hero h1 { color: white; margin: 0; font-size: 2rem; }
  .hero p { color: #dbeafe; margin: .45rem 0 0; }
  div[data-testid="stMetric"] { background: white; padding: 1rem; border-radius: 14px;
    border: 1px solid #e5eaf2; }
  .hint { color: #64748b; font-size: .9rem; }
</style>
""", unsafe_allow_html=True)

st.sidebar.title("📈 RetailForecast")
st.sidebar.caption("Retail Store Sales Prediction")
page = st.sidebar.radio("NAVIGATION", ["Home", "Upload & Data", "Sales Prediction", "Reports"])
st.sidebar.markdown("---")
st.sidebar.caption("BCA Data Science Project")
st.sidebar.caption("Ajinkya Sarode · Krushna Shiware")

if "df" not in st.session_state:
    st.session_state.df = None
if "clean" not in st.session_state:
    st.session_state.clean = None
if "model_results" not in st.session_state:
    st.session_state.model_results = None
if "trained_model" not in st.session_state:
    st.session_state.trained_model = None
if "feature_meta" not in st.session_state:
    st.session_state.feature_meta = None

def build_features(frame, date_col, target_col):
    data = frame.copy()
    dates = pd.to_datetime(data[date_col], errors="coerce")
    data["__year"] = dates.dt.year
    data["__month"] = dates.dt.month
    data["__day"] = dates.dt.day
    data["__dayofweek"] = dates.dt.dayofweek
    data["__quarter"] = dates.dt.quarter
    X = data.drop(columns=[target_col, date_col], errors="ignore")
    y = pd.to_numeric(data[target_col], errors="coerce")
    return X, y

def make_pipeline(X, model_kind):
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ], remainder="drop")
    estimator = LinearRegression() if model_kind == "Linear Regression" else RandomForestRegressor(
        n_estimators=250, random_state=42, min_samples_leaf=1, n_jobs=-1
    )
    return Pipeline([("preprocess", prep), ("model", estimator)])

def train_models(clean, date_col, target_col):
    ordered = clean.sort_values(date_col).reset_index(drop=True)
    X, y = build_features(ordered, date_col, target_col)
    if len(ordered) < 10:
        raise ValueError("At least 10 valid records are required for a chronological train/test split.")
    split = max(1, int(len(ordered) * 0.8))
    if split >= len(ordered):
        split = len(ordered) - 1
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    results = []
    for name in ["Linear Regression", "Random Forest"]:
        pipe = make_pipeline(X_train, name)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results.append({
            "Model": name,
            "MAE": float(mean_absolute_error(y_test, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred))),
            "R²": float(r2_score(y_test, pred)) if len(y_test) > 1 else np.nan,
            "Predictions": pred,
            "Actual": y_test.to_numpy(),
            "Test dates": ordered[date_col].iloc[split:].to_numpy()
        })
    # Refit both candidates on all available history; choose lower held-out MAE.
    best = min(results, key=lambda z: z["MAE"])
    final_model = make_pipeline(X, best["Model"])
    final_model.fit(X, y)
    return results, final_model, X, best["Model"]

def clean_data(raw, date_col, target_col):
    data = raw.copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data[target_col] = pd.to_numeric(data[target_col], errors="coerce")
    before = len(data)
    duplicates = int(data.duplicated().sum())
    data = data.drop_duplicates()
    missing_date = int(data[date_col].isna().sum())
    missing_target = int(data[target_col].isna().sum())
    data = data.dropna(subset=[date_col, target_col])
    return data.sort_values(date_col).reset_index(drop=True), {
        "Rows before cleaning": before,
        "Duplicate rows removed": duplicates,
        "Invalid/missing dates": missing_date,
        "Invalid/missing sales": missing_target,
        "Valid rows": len(data)
    }

def predict_row(raw_row, date_col, target_col, feature_cols, prediction_date):
    row = raw_row.copy()
    row[date_col] = pd.Timestamp(prediction_date)
    row[target_col] = 0.0
    X, _ = build_features(pd.DataFrame([row]), date_col, target_col)
    return X

def fmt_money(v):
    return f"₹{v:,.2f}"

if page == "Home":
    st.markdown("""
    <div class="hero">
      <h1>Retail Store Sales Prediction</h1>
      <p>Understand historical sales, compare machine-learning models and estimate future demand.</p>
    </div>
    """, unsafe_allow_html=True)
    st.subheader("Welcome to RetailForecast")
    st.write("Upload a structured sales CSV file to explore trends, evaluate prediction models and generate a sales estimate.")
    c1, c2, c3 = st.columns(3)
    c1.metric("ML Models", "2", "Linear Regression · Random Forest")
    c2.metric("Input format", "CSV", "Date and sales columns required")
    c3.metric("Evaluation", "MAE / RMSE", "Chronological hold-out")
    st.markdown("### How it works")
    steps = st.columns(4)
    for col, title, desc in zip(steps, ["01 · Upload", "02 · Clean", "03 · Train", "04 · Predict"],
        ["Import your sales history", "Validate dates and sales", "Compare two regression models", "View estimates and export reports"]):
        with col:
            st.markdown(f"**{title}**")
            st.caption(desc)
    st.info("Start with **Upload & Data** in the sidebar. A sample dataset is included in the project ZIP.")
    st.caption("Academic prototype: predictions are estimates and depend on the quality and relevance of uploaded historical data.")

elif page == "Upload & Data":
    st.markdown("## Upload & Data Preview")
    uploaded = st.file_uploader("Upload your retail sales CSV", type=["csv"])
    if uploaded is not None:
        try:
            raw = pd.read_csv(uploaded)
            if raw.empty:
                st.error("The uploaded CSV has no data rows.")
                st.stop()
            st.session_state.df = raw
        except Exception as e:
            st.error(f"Could not read this CSV file: {e}")
    raw = st.session_state.df
    if raw is None:
        st.info("Upload a CSV file to continue.")
        st.stop()
    st.success(f"File loaded: {len(raw):,} rows · {len(raw.columns)} columns")
    st.write("### Dataset preview")
    st.dataframe(raw.head(20), use_container_width=True)
    left, right = st.columns(2)
    with left:
        date_col = st.selectbox("Select date column", raw.columns, index=0)
    with right:
        default_sales = list(raw.columns).index("sales") if "sales" in raw.columns else min(1, len(raw.columns)-1)
        target_col = st.selectbox("Select sales / target column", raw.columns, index=default_sales)
    if date_col == target_col:
        st.error("Date and sales columns must be different.")
        st.stop()
    if st.button("Validate & Clean Dataset", type="primary"):
        clean, quality = clean_data(raw, date_col, target_col)
        if clean.empty:
            st.error("No valid records remain after cleaning. Check the selected columns.")
        else:
            st.session_state.clean = clean
            st.session_state.quality = quality
            st.session_state.date_col = date_col
            st.session_state.target_col = target_col
            st.session_state.model_results = None
            st.session_state.trained_model = None
    if st.session_state.clean is not None:
        clean = st.session_state.clean
        st.markdown("### Data quality report")
        q = st.session_state.quality
        cols = st.columns(len(q))
        for col, (k, v) in zip(cols, q.items()):
            col.metric(k, f"{v:,}")
        st.dataframe(clean.head(20), use_container_width=True)
        st.caption("Duplicate rows are removed. Rows with invalid dates or non-numeric/missing target sales are excluded. Extreme sales values are not automatically removed.")

elif page == "Sales Prediction":
    st.markdown("## Sales Prediction")
    clean = st.session_state.clean
    if clean is None:
        st.warning("Please upload and validate a dataset first.")
        st.stop()
    date_col, target_col = st.session_state.date_col, st.session_state.target_col
    st.write(f"Training data: **{len(clean):,} valid records** · Target: **{target_col}**")
    if st.button("Train & Compare Models", type="primary"):
        try:
            with st.spinner("Training and evaluating models on later, held-out records..."):
                results, model, X, best_name = train_models(clean, date_col, target_col)
            st.session_state.model_results = results
            st.session_state.trained_model = model
            st.session_state.feature_meta = {
                "date_col": date_col, "target_col": target_col,
                "feature_cols": [c for c in clean.columns if c not in [date_col, target_col]],
                "best_name": best_name
            }
            st.success(f"Training complete. Best model by held-out MAE: {best_name}")
        except Exception as e:
            st.error(str(e))
    results = st.session_state.model_results
    if results:
        metric_rows = [{"Model": r["Model"], "MAE": r["MAE"], "RMSE": r["RMSE"], "R²": r["R²"]} for r in results]
        st.dataframe(pd.DataFrame(metric_rows).style.format({"MAE":"{:.2f}","RMSE":"{:.2f}","R²":"{:.3f}"}), use_container_width=True)
        best = min(results, key=lambda z:z["MAE"])
        st.markdown(f"### Selected model: {best['Model']}")
        c1,c2 = st.columns(2)
        c1.metric("MAE", f"{best['MAE']:,.2f}")
        c2.metric("RMSE", f"{best['RMSE']:,.2f}")
        fig, ax = plt.subplots(figsize=(10,4))
        ax.plot(pd.to_datetime(best["Test dates"]), best["Actual"], label="Actual", marker="o")
        ax.plot(pd.to_datetime(best["Test dates"]), best["Predictions"], label="Predicted", marker="o", linestyle="--")
        ax.set_title("Actual vs Predicted Sales (held-out records)")
        ax.set_xlabel("Date"); ax.set_ylabel(target_col); ax.legend(); ax.grid(alpha=.25)
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.markdown("### Generate a new estimate")
        meta = st.session_state.feature_meta
        raw_features = meta["feature_cols"]
        with st.form("prediction_form"):
            prediction_date = st.date_input("Forecast date", value=date.today())
            values = {}
            cols = st.columns(2)
            for i, colname in enumerate(raw_features):
                series = clean[colname]
                with cols[i % 2]:
                    if pd.api.types.is_numeric_dtype(series):
                        default = float(pd.to_numeric(series, errors="coerce").median())
                        values[colname] = st.number_input(colname, value=default)
                    else:
                        opts = series.dropna().astype(str).value_counts().head(30).index.tolist()
                        opts = opts or ["Unknown"]
                        values[colname] = st.selectbox(colname, opts)
            submitted = st.form_submit_button("Predict Sales", type="primary")
        if submitted:
            row = {date_col: pd.Timestamp(prediction_date), target_col: 0.0, **values}
            Xnew, _ = build_features(pd.DataFrame([row]), date_col, target_col)
            try:
                estimate = float(st.session_state.trained_model.predict(Xnew)[0])
                st.success(f"Estimated sales: {fmt_money(estimate)}")
                st.caption("This is a model estimate, not a guaranteed result.")
                st.session_state.last_prediction = {"Forecast Date": str(prediction_date), "Predicted Sales": estimate, "Model": meta["best_name"]}
            except Exception as e:
                st.error(f"Prediction could not be generated: {e}")

elif page == "Reports":
    st.markdown("## Reports & Exports")
    clean = st.session_state.clean
    if clean is None:
        st.info("Upload and validate a dataset first.")
        st.stop()
    date_col, target_col = st.session_state.date_col, st.session_state.target_col
    c1,c2,c3 = st.columns(3)
    c1.metric("Total sales", fmt_money(clean[target_col].sum()))
    c2.metric("Average sales", fmt_money(clean[target_col].mean()))
    c3.metric("Valid records", f"{len(clean):,}")
    st.markdown("### Sales trend")
    daily = clean.groupby(date_col, as_index=False)[target_col].sum()
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(daily[date_col], daily[target_col], marker="o", linewidth=1.5)
    ax.set_title("Sales by Date"); ax.set_xlabel("Date"); ax.set_ylabel(target_col); ax.grid(alpha=.25)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.markdown("### Export cleaned dataset")
    csv = clean.to_csv(index=False).encode("utf-8")
    st.download_button("Download cleaned sales CSV", csv, "cleaned_sales_report.csv", "text/csv")
    if st.session_state.model_results:
        metric_rows = [{"Model":r["Model"],"MAE":r["MAE"],"RMSE":r["RMSE"],"R2":r["R²"]} for r in st.session_state.model_results]
        st.markdown("### Model evaluation")
        st.dataframe(pd.DataFrame(metric_rows), use_container_width=True)
        st.download_button("Download model metrics CSV", pd.DataFrame(metric_rows).to_csv(index=False).encode("utf-8"), "model_metrics.csv", "text/csv")
    if st.session_state.get("last_prediction"):
        st.markdown("### Latest prediction")
        st.json(st.session_state.last_prediction)
        pred_csv = pd.DataFrame([st.session_state.last_prediction]).to_csv(index=False).encode("utf-8")
        st.download_button("Download prediction CSV", pred_csv, "sales_prediction.csv", "text/csv")
