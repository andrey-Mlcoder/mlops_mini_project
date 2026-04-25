import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error


def load_data():
    project_dir = Path(__file__).resolve().parent.parent.parent
    data_path = project_dir / 'data' / 'winequality-red.csv'
    df = pd.read_csv(data_path)
    return df

def train_linear_model(alpha=1, random_state=42,test_size=0.2):
    df = load_data()
    model = Ridge(alpha=alpha, random_state=random_state)
    X = df.drop('quality', axis=1)
    y = df['quality']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    metrics = {
         'MSE': mean_squared_error(y_test, y_pred),
         'MAE': mean_absolute_error(y_test, y_pred)}
    return model, metrics

def train_random_forest_model(max_depth=10, min_samples_split=2,
                              random_state=42, test_size=0.2, n_estimators=100):
    df = load_data()
    model = RandomForestRegressor(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=random_state,
        n_estimators=n_estimators
    )
    X = df.drop('quality', axis=1)
    y = df['quality']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        'MSE': mean_squared_error(y_test, y_pred),
        'MAE': mean_absolute_error(y_test, y_pred)
    }
    return model, metrics
