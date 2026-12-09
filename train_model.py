import numpy as np
import joblib
import os

from tensorflow.keras.datasets import boston_housing
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input

from sklearn.preprocessing import StandardScaler


# ==========================================
# 1. CREATE MODEL DIRECTORY
# ==========================================

os.makedirs("model", exist_ok=True)


# ==========================================
# 2. LOAD BOSTON HOUSING DATASET
# ==========================================

print("Loading Boston Housing Dataset...")

(X_train, y_train), (X_test, y_test) = boston_housing.load_data()


print("Training Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


# ==========================================
# 3. DATA SCALING
# ==========================================

scaler = StandardScaler()

# Fit only on training data
X_train_scaled = scaler.fit_transform(X_train)

# Transform test data using same scaler
X_test_scaled = scaler.transform(X_test)


# ==========================================
# 4. BUILD ANN MODEL
# ==========================================

model = Sequential([
    
    Input(shape=(13,)),
    
    Dense(64, activation="relu"),
    
    Dense(32, activation="relu"),
    
    Dense(16, activation="relu"),
    
    # Regression Output Layer
    Dense(1)
])


# ==========================================
# 5. COMPILE MODEL
# ==========================================

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)


# ==========================================
# 6. TRAIN MODEL
# ==========================================

print("\nTraining Model...")

history = model.fit(
    X_train_scaled,
    y_train,
    epochs=100,
    batch_size=16,
    validation_split=0.2,
    verbose=1
)


# ==========================================
# 7. MODEL EVALUATION
# ==========================================

loss, mae = model.evaluate(
    X_test_scaled,
    y_test,
    verbose=0
)

print("\nModel Evaluation")

print("Test Loss:", loss)

print("Test MAE:", mae)


# ==========================================
# 8. SAVE MODEL
# ==========================================

model.save("model/ann_model.keras")

print("\nANN Model Saved Successfully!")


# ==========================================
# 9. SAVE SCALER
# ==========================================

joblib.dump(
    scaler,
    "model/scaler.pkl"
)

print("Scaler Saved Successfully!")


# ==========================================
# 10. TEST PREDICTION
# ==========================================

new_data = np.array([[
    0.02,
    18,
    2.5,
    0,
    0.45,
    6.5,
    65,
    4.5,
    1,
    300,
    15,
    390,
    5
]])


# Scale new data
new_data_scaled = scaler.transform(new_data)


# Prediction
prediction = model.predict(new_data_scaled)


print("\nPredicted House Price:")

print(prediction[0][0])