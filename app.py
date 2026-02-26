import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import GradientBoostingRegressor
from scipy.stats import randint, uniform

# Streamlit Config
st.set_page_config(page_title="🏡 House Price Predictor", layout="wide")

MODEL_FILE = "model.pkl"
FEATURES_FILE = "train_features.pkl"
PRED_HISTORY = "predictions.csv"

# Features used
FEATURES = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "YearBuilt",
    "YearRemodAdd",
    "1stFlrSF",
    "BsmtFinSF1",
]

# --------------------------
# LOAD MODEL
# --------------------------
def load_model():
    if os.path.exists(MODEL_FILE) and os.path.exists(FEATURES_FILE):
        model = joblib.load(MODEL_FILE)
        feat = joblib.load(FEATURES_FILE)
        return model, feat
    return None, None


# --------------------------
# TRAINING FUNCTION (GBR ONLY)
# --------------------------
def train_model(df):

    X = df[FEATURES]
    y = df["SalePrice"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Preprocessing Pipeline
    base_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # -------------------------------
    # GRADIENT BOOSTING Regressor
    # -------------------------------
    gbr = GradientBoostingRegressor(random_state=42)

    full_pipe = Pipeline([
        ("prep", base_pipe),
        ("model", gbr)
    ])

    # Hyperparameter Search (Random)
    gbr_params = {
        "model__n_estimators": randint(200, 900),
        "model__learning_rate": uniform(0.01, 0.2),
        "model__max_depth": randint(2, 7),
        "model__subsample": uniform(0.7, 0.3),
    }

    search = RandomizedSearchCV(
        full_pipe,
        param_distributions=gbr_params,
        n_iter=20,
        scoring="neg_mean_squared_error",
        cv=3,
        random_state=42,
        n_jobs=-1
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    # Compute Test RMSE
    y_pred = best_model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    # Save model + features
    joblib.dump(best_model, MODEL_FILE)
    joblib.dump(FEATURES, FEATURES_FILE)

    return float(rmse), search.best_params_


# --------------------------
# PREDICT FUNCTION
# --------------------------
def predict_price(inputs):
    model, features = load_model()
    if model is None:
        return None

    X = pd.DataFrame([inputs])
    for col in features:
        if col not in X.columns:
            X[col] = 0

    X = X[features]
    return model.predict(X)[0]


# --------------------------
# SIDEBAR
# --------------------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Train Model", "Predict", "History", ])


# --------------------------
# HOME PAGE
# --------------------------
if page == "Home":
    st.title("🏡 House Price Prediction (Gradient Boosting Only)")
    st.write("""
    ✔ Train model using ONLY **Gradient Boosting Regressor**  
    ✔ Predict house prices  
    ✔ View prediction history   
    """)


# --------------------------
# TRAIN MODEL PAGE
# --------------------------
elif page == "Train Model":
    st.title("🛠 Train Gradient Boosting Model")

    file = st.file_uploader("Upload train.csv", type=["csv"])

    if file:
        df = pd.read_csv(file)
        st.write(df.head())

        if "SalePrice" not in df.columns:
            st.error("❌ 'SalePrice' column missing in file.")
        else:
            if st.button("Train Model Now"):
                with st.spinner("Training Gradient Boosting... Please wait..."):
                    rmse, params = train_model(df)

                st.success("🎉 Training Completed!")
                st.write(f"### Test RMSE: `{rmse:.2f}`")
                st.write("### Best Hyperparameters:")
                st.json(params)


# --------------------------
# PREDICT PAGE
# --------------------------
elif page == "Predict":
    st.title("🏠 Predict House Price")

    model, _ = load_model()
    if model is None:
        st.error("❌ No trained model found! Train model first.")
    else:
        cols = st.columns(2)
        inputs = {}

        for i, f in enumerate(FEATURES):
            inputs[f] = cols[i % 2].number_input(f, value=100.0)

        if st.button("Predict Price"):
            price = predict_price(inputs)
            st.success(f"💰 Predicted Price: **${price:,.2f}**")

            # Save Prediction
            row = {**inputs, "price": price, "timestamp": datetime.now().isoformat()}
            pd.DataFrame([row]).to_csv(
                PRED_HISTORY,
                mode="a",
                header=not os.path.exists(PRED_HISTORY),
                index=False
            )


# --------------------------
# HISTORY PAGE
# --------------------------
elif page == "History":
    st.title("📜 Prediction History")

    if not os.path.exists(PRED_HISTORY):
        st.info("No predictions yet.")
    else:
        df = pd.read_csv(PRED_HISTORY)
        st.dataframe(df)



