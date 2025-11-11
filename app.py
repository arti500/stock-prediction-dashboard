import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import plotly.graph_objects as go

st.set_page_config(page_title="Stock Price Prediction Dashboard", layout="wide")

st.title("📈 Stock Price Direction Prediction (Next Day)")

# ---- USER INPUTS ----
symbol = st.text_input("Yahoo Finance Ticker", "RELIANCE.NS")
history_period = st.selectbox("History Period", ["6mo", "1y", "2y", "5y"], index=1)
interval = st.selectbox("Interval", ["1d", "1h", "30m", "15m"], index=0)

# ---- DOWNLOAD DATA ----
data = yf.download(symbol, period=history_period, interval=interval)

# Fix MultiIndex Columns
if isinstance(data.columns, pd.MultiIndex):
    data.columns = [col[0] for col in data.columns]

# Show Raw Data
st.subheader("📊 Raw Price Data")
st.write(data.tail())

# ---- FEATURE ENGINEERING ----
def add_features(df):
    df["Return"] = df["Close"].pct_change()
    df["MA_7"] = df["Close"].rolling(7).mean()
    df["MA_21"] = df["Close"].rolling(21).mean()
    df["RSI_14"] = df["Close"].diff().apply(lambda x: max(x,0)).rolling(14).mean() / \
                    df["Close"].diff().abs().rolling(14).mean()
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    df = df.dropna()
    return df

data = add_features(data)

features = ["Return", "MA_7", "MA_21", "RSI_14"]
X = data[features]
y = data["Target"]

model_file = f"{symbol.replace('.', '_')}_model.pkl"

# ---- MODEL LOAD / TRAIN ----
try:
    model = joblib.load(model_file)
    st.success("✅ Loaded saved model")
except:
    st.warning("⚠ No saved model found. Training a new one...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)
    model = RandomForestClassifier()
    model.fit(X_train, y_train)
    joblib.dump(model, model_file)
    st.success("✅ New model trained & saved")

# ---- PREDICT ----
prediction = model.predict(X.iloc[-1:].values)[0]
prob = model.predict_proba(X.iloc[-1:].values)[0][prediction]

if prediction == 1:
    st.success(f"📈 Prediction: Price likely to **INCREASE** tomorrow (Confidence: {prob:.2f})")
else:
    st.error(f"📉 Prediction: Price likely to **DECREASE** tomorrow (Confidence: {prob:.2f})")

# ---- MODEL ACCURACY ----
X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
st.write(f"✅ **Model Accuracy:** {accuracy:.2f}")

# ---- CLOSING PRICE CHART ----
st.subheader("📉 Closing Price Chart")
st.line_chart(data["Close"])

# ---- CANDLESTICK CHART ----
st.subheader("📈 Candlestick Chart")

fig = go.Figure(data=[
    go.Candlestick(
        x=data.index,
        open=data['Open'],
        high=data['High'],
        low=data['Low'],
        close=data['Close']
    )
])

fig.update_layout(height=500, xaxis_rangeslider_visible=False)
st.plotly_chart(fig, use_container_width=True)
