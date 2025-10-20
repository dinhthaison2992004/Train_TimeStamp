import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import plotly.graph_objects as go

def load_data_from_binance():
    url = 'https://api.binance.com/api/v3/klines'
    params = {
        'symbol': 'BTCUSDT',   # BTC/USDT pair
        'interval': '1d',      # Data interval (1 day)
        'limit': 1000          # Number of data points (maximum limit is 1000)
    }
    response = requests.get(url, params=params)
    data = response.json()

    df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time', 'quote_asset_volume', 'number_of_trades', 'taker_buy_base_asset_volume', 'taker_buy_quote_asset_volume', 'ignore'])
    
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

    df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']].astype({
        'open': float,
        'high': float,
        'low': float,
        'close': float,
        'volume': float
    })

    return df

def preprocess_data(df):
    df['days_since_start'] = (df['timestamp'] - df['timestamp'].min()).dt.days
    df['high_low_diff'] = df['high'] - df['low']
    df['high_close_diff'] = df['high'] - df['close']
    df['low_close_diff'] = df['low'] - df['close']
    return df

def prepare_features_target(df):
    X = df[['days_since_start', 'high_low_diff', 'high_close_diff', 'low_close_diff', 'volume']]
    y = df['close']
    return X, y

# Polynomial features
def add_polynomial_features(X, degree=3):
    poly = PolynomialFeatures(degree)
    return poly.fit_transform(X)

# Step 4: Train the Linear Regression model
def train_model(X_train, y_train):
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def make_predictions(model, X):
    return model.predict(X)

def plot_data(df, y, y_pred, future_dates, future_preds):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=y,
        mode='lines+markers',
        name='Actual Prices',
        line=dict(color='blue'),
        marker=dict(size=5, color='blue')
    ))

    fig.add_trace(go.Scatter(
        x=df['timestamp'],
        y=y_pred,
        mode='lines',
        name='Predicted Prices',
        line=dict(color='red', dash='dash')
    ))

    fig.add_trace(go.Scatter(
        x=future_dates,
        y=future_preds,
        mode='lines',
        name='Future Predicted Prices',
        line=dict(color='green', dash='dot')
    ))

    fig.update_layout(
        title="Bitcoin Prices Prediction (including Future Predictions)",
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        xaxis=dict(tickformat='%Y-%m-%d'),
        template="plotly_dark"
    )

    fig.show()

def evaluate_model(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"Model Evaluation Metrics:")
    print(f"Mean Absolute Error: {mae}")
    print(f"Mean Squared Error: {mse}")
    print(f"R-squared: {r2}")

def main(days_to_predict=180):
    df = load_data_from_binance()
    df = preprocess_data(df)
    
    X, y = prepare_features_target(df)
    
    X_poly = add_polynomial_features(X, degree=3)
    
    X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.2, random_state=42)
    
    model = train_model(X_train, y_train)
    
    y_pred = make_predictions(model, X_poly)
    
    evaluate_model(y_test, make_predictions(model, X_test))
    
    last_date = df['timestamp'].max()
    future_dates = [last_date + timedelta(days=i) for i in range(1, days_to_predict + 1)]
    
    daily_changes = df['close'].pct_change().dropna()  
    daily_volatility = daily_changes.std() 
    
    future_days = [(last_date - df['timestamp'].min()).days + i for i in range(1, days_to_predict + 1)]
    future_df = pd.DataFrame({
        'days_since_start': future_days,
        'high_low_diff': [df['high_low_diff'].mean() * (1 + np.random.normal(0, daily_volatility)) for _ in range(days_to_predict)],
        'high_close_diff': [df['high_close_diff'].mean() * (1 + np.random.normal(0, daily_volatility)) for _ in range(days_to_predict)],
        'low_close_diff': [df['low_close_diff'].mean() * (1 + np.random.normal(0, daily_volatility)) for _ in range(days_to_predict)],
        'volume': [df['volume'].mean() * (1 + np.random.normal(0, 0.01)) for _ in range(days_to_predict)]  # Random noise for volume
    })
    
    future_X_poly = add_polynomial_features(future_df, degree=3)
    
    future_preds = make_predictions(model, future_X_poly)
    
    plot_data(df, y, y_pred, future_dates, future_preds)

if __name__ == "__main__":
    main(days_to_predict=365) 
