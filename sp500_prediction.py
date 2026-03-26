import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
import matplotlib.pyplot as plt
import warnings

# Ignore warnings for clean output
warnings.filterwarnings('ignore')

def main():
    # =========================================================================
    # 1. Data Fetching (Including Macroeconomic Features)
    # =========================================================================
    print("Fetching S&P 500, VIX, and TNX data from yfinance...")
    
    # ✅ COMMENTS: Macroeconomic Features
    # We bring in VIX (CBOE Volatility Index) to provide a measure of market fear 
    # and TNX (10-Year Treasury Yield) to proxy for the macroeconomic interest rate environment.
    tickers = ['^GSPC', '^VIX', '^TNX']
    df_raw = yf.download(tickers, start='2021-01-01', end='2025-12-31')

    # Ensure index is timezone naive
    df_raw.index = pd.to_datetime(df_raw.index).tz_localize(None)
    df_raw = df_raw.sort_index()

    # Create a clean DataFrame taking slices of the MultiIndex df_raw
    df = pd.DataFrame(index=df_raw.index)
    
    df['Close']  = df_raw['Close']['^GSPC']
    df['High']   = df_raw['High']['^GSPC']
    df['Low']    = df_raw['Low']['^GSPC']
    df['Open']   = df_raw['Open']['^GSPC']
    df['Volume'] = df_raw['Volume']['^GSPC']

    # Assign Macro features
    df['VIX_Close'] = df_raw['Close']['^VIX']
    df['TNX_Close'] = df_raw['Close']['^TNX']

    # Ffill missing values if any macroeconomic indicator was unpublished on a trading day (e.g. bond market holiday)
    df = df.ffill()

    # =========================================================================
    # 2. Target Transformation (Predicting Returns)
    # =========================================================================
    print("Transforming Target into Daily Returns...")
    
    df['Target_Return'] = df['Close'].pct_change()
    df['Actual_Close'] = df['Close']

    # =========================================================================
    # 3. Advanced Feature Engineering (Technical Indicators)
    # =========================================================================
    print("Calculating Technical Indicators...")
    
    # a) RSI (14-day)
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss
    df['RSI_14'] = 100 - (100 / (1 + rs))

    # b) MACD
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = ema12 - ema26
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()

    # c) Bollinger Bands
    sma20 = df['Close'].rolling(window=20).mean()
    std20 = df['Close'].rolling(window=20).std()
    df['BB_Upper'] = sma20 + (std20 * 2)
    df['BB_Lower'] = sma20 - (std20 * 2)
    df['BB_pB'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])

    # d) Volume Rate of Change
    df['Volume_ROC_5'] = df['Volume'].pct_change(periods=5).replace([np.inf, -np.inf], 0)

    # e) ATR (14-day)
    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift(1)).abs()
    low_close = (df['Low'] - df['Close'].shift(1)).abs()
    ranges = pd.DataFrame({'hl': high_low, 'hc': high_close, 'lc': low_close})
    df['ATR_14'] = ranges.max(axis=1).rolling(14).mean()

    # =========================================================================
    # 4. Strict Look-ahead Bias Prevention (shift(1))
    # =========================================================================
    print("Applying shift(1) to ALL features...")
    
    # Include new macro features into base features
    base_features = [
        'Close', 'Volume', 'RSI_14', 'MACD', 'MACD_Signal', 
        'BB_Upper', 'BB_Lower', 'BB_pB', 'Volume_ROC_5', 'ATR_14',
        'VIX_Close', 'TNX_Close'
    ]
    
    feature_cols = []
    # ✅ COMMENTS: By shifting ALL features (including VIX & TNX) by 1 day, 
    # we enforce a strictly causal structure. The Target_Return for day T 
    # relies purely on information available at the close of day T-1.
    for col in base_features:
        lag_col = f'{col}_lag1'
        df[lag_col] = df[col].shift(1)
        feature_cols.append(lag_col)

    df = df.dropna(subset=feature_cols + ['Target_Return', 'Actual_Close'])

    # =========================================================================
    # 5. Data Splitting (Strictly Chronological)
    # =========================================================================
    print("Splitting datasets chronologically...")
    train_df = df.loc['2021-01-01':'2024-12-31']
    test_df  = df.loc['2025-01-01':'2025-12-31']

    X_train, y_train = train_df[feature_cols], train_df['Target_Return']
    X_test,  y_test  = test_df[feature_cols],  test_df['Target_Return']

    assert X_train.index[-1] < X_test.index[0], "Data splitting is not chronological!"

    # =========================================================================
    # 6. Hyperparameter Tuning (Training Set ONLY)
    # =========================================================================
    print("Performing Hyperparameter Tuning on Training Set...")
    
    # ✅ COMMENTS: Hyperparameter Tuning Protocol
    # We MUST avoid leaking future validation information into our training folds.
    # Standard K-Fold randomly shuffles data. Instead, we use `TimeSeriesSplit`, 
    # which ensures each fold respects chronological order (Train on past -> Validate on short future window).
    tscv = TimeSeriesSplit(n_splits=3)

    # a) Tune Random Forest
    rf_param_grid = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [3, 5, 10, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    rf_search = RandomizedSearchCV(
        RandomForestRegressor(random_state=42, n_jobs=-1),
        param_distributions=rf_param_grid,
        n_iter=15, cv=tscv, scoring='neg_mean_squared_error',
        random_state=42, n_jobs=-1
    )
    rf_search.fit(X_train, y_train)
    best_rf = rf_search.best_estimator_
    print(f"  Best RF Params: {rf_search.best_params_}")

    # b) Tune XGBoost
    xgb_param_grid = {
        'n_estimators': [50, 100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7, 9],
        'subsample': [0.7, 0.8, 1.0],
        'colsample_bytree': [0.7, 0.8, 1.0]
    }
    xgb_search = RandomizedSearchCV(
        XGBRegressor(random_state=42, n_jobs=-1),
        param_distributions=xgb_param_grid,
        n_iter=15, cv=tscv, scoring='neg_mean_squared_error',
        random_state=42, n_jobs=-1
    )
    xgb_search.fit(X_train, y_train)
    best_xgb = xgb_search.best_estimator_
    print(f"  Best XGB Params: {xgb_search.best_params_}")

    # =========================================================================
    # 7. Price Reconstruction
    # =========================================================================
    print("Predicting Returns and Reconstructing Prices for 2025...")
    # Use best tuned models to predict target returns directly on test set
    rf_pred_return = best_rf.predict(X_test)
    xgb_pred_return = best_xgb.predict(X_test)

    # Reconstruct closing price via T-1's Actual Close
    test_df = test_df.copy()
    test_df['RF_Pred_Close'] = test_df['Close_lag1'] * (1 + rf_pred_return)
    test_df['XGB_Pred_Close'] = test_df['Close_lag1'] * (1 + xgb_pred_return)

    # =========================================================================
    # 8. Evaluation & Visualization
    # =========================================================================
    actual_prices = test_df['Actual_Close']

    rf_mse = mean_squared_error(actual_prices, test_df['RF_Pred_Close'])
    xgb_mse = mean_squared_error(actual_prices, test_df['XGB_Pred_Close'])

    print("\n" + "="*50)
    print("Optimized Price Evaluation (2025 Testing Set)")
    print("="*50)
    print(f"Tuned Random Forest MSE: {rf_mse:,.2f}")
    print(f"Tuned XGBoost MSE:       {xgb_mse:,.2f}")
    print("="*50 + "\n")

    # Plot
    plt.figure(figsize=(14, 7))
    plt.grid(True, linestyle='--', alpha=0.7)

    plt.plot(test_df.index, actual_prices, label='Actual ^GSPC Close', color='black', linewidth=2)
    plt.plot(test_df.index, test_df['RF_Pred_Close'], label=f'Tuned RF (MSE: {rf_mse:,.0f})', color='dodgerblue', alpha=0.8)
    plt.plot(test_df.index, test_df['XGB_Pred_Close'], label=f'Tuned XGB (MSE: {xgb_mse:,.0f})', color='crimson', alpha=0.8)

    plt.title('S&P 500 Price Reconstruction: Optimized Models with Macro Features (2025)', fontsize=16, fontweight='bold')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('S&P 500 Closing Price (USD)', fontsize=12)
    plt.legend(loc='best', fontsize=12)
    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
