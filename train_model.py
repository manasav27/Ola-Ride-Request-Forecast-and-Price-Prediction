import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import joblib
import os
from joblib import Memory

# Optional: create a caching directory
cachedir = './cachedir'
memory = Memory(location=cachedir, verbose=0)

# Load the dataset
file_path = "ride_data.csv"

if not os.path.exists(file_path):
    print("❌ ride_data.csv not found!")
    exit()

df = pd.read_csv(file_path)

# Data Cleaning
# Remove rows where predicted_price is zero or negative
df = df[df['predicted_price'] > 0]

# Remove outliers (prices that are too high or too low)
Q1 = df['predicted_price'].quantile(0.25)
Q3 = df['predicted_price'].quantile(0.75)
IQR = Q3 - Q1
df = df[~((df['predicted_price'] < (Q1 - 1.5 * IQR)) | (df['predicted_price'] > (Q3 + 1.5 * IQR)))]

# Check if we have enough data
if df.shape[0] < 10:
    print(f"⚠️ Not enough quality data (need at least 10 rows, have {df.shape[0]})")
    exit()

# Feature Engineering
df['price_per_km'] = df['predicted_price'] / df['distance_km']
df['hour_sin'] = np.sin(2 * np.pi * df['hour']/24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour']/24)
df['day_sin'] = np.sin(2 * np.pi * df['day_of_week']/7)
df['day_cos'] = np.cos(2 * np.pi * df['day_of_week']/7)

# Define features and target
features = ['distance_km', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'is_weekend',
            'weather_condition', 'event_nearby', 'temperature', 'ride_type']
target = 'predicted_price'

# Split data
X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Preprocessing
categorical_features = ['weather_condition', 'event_nearby', 'ride_type']
numeric_features = ['distance_km', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'is_weekend', 'temperature']

preprocessor = ColumnTransformer([
    ('num', Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ]), numeric_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
])

# Enhanced model with corrected parameters
model = Pipeline([
    ('preprocess', preprocessor),
    ('regressor', RandomForestRegressor(
        n_estimators=1000,  # Increased number of trees
        min_samples_leaf=3,  # Reduced minimum samples per leaf
        max_depth=30,  # Increased max depth
        max_features='sqrt',
        random_state=42,
        n_jobs=-1  # Use all available cores
    ))
], memory=memory)

# Train the model
print("🚀 Training the enhanced model...")
model.fit(X_train, y_train)

# Evaluate
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)
print(f"✅ Model trained - Train R²: {train_score:.2f}, Test R²: {test_score:.2f}")

# Feature importance
feature_names = numeric_features + list(model.named_steps['preprocess'].named_transformers_['cat'].get_feature_names_out(categorical_features))
importances = model.named_steps['regressor'].feature_importances_
print("\n🔍 Feature Importances:")
for name, importance in zip(feature_names, importances):
    print(f"{name}: {importance:.4f}")

# Warning for poor performance
if test_score < 0.5:
    print("\n⚠️ WARNING: Model performance is poor!")
    print("Try these solutions:")
    print("1. Add more training data (at least 50-100 good samples)")
    print("2. Check for errors in your CSV file")
    print("3. Make sure 'predicted_price' values are realistic")

# Save the model
joblib.dump(model, 'price_model.pkl')
print("💾 Model saved as 'price_model.pkl'")

# Print some sample predictions
sample = X_train.iloc[:3]
print("\n🔍 Sample predictions:")
print(sample)
print("Predicted:", model.predict(sample))
print("Actual:", y_train.iloc[:3].values)


