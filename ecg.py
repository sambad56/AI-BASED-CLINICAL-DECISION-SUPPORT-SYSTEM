import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Bidirectional, LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split

# 1. Load MIT-BIH Dataset
df = pd.read_csv("dataset/mitbih_train.csv", header=None)

X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values
y = np.where(y > 0, 1, 0) # Convert to Binary: 0=Normal, 1=Abnormal

# Reshape for CNN-LSTM: (samples, timesteps, features)
X = X.reshape(X.shape[0], X.shape[1], 1)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Build CNN-BiLSTM Architecture
model = Sequential([
    # Step A: Spatial Feature Extraction (CNN)
    Conv1D(filters=64, kernel_size=5, activation='relu', input_shape=(X.shape[1], 1)),
    MaxPooling1D(pool_size=2),
    Conv1D(filters=128, kernel_size=5, activation='relu'),
    MaxPooling1D(pool_size=2),
    
    # Step B: Temporal Sequence Learning (BiLSTM)
    Bidirectional(LSTM(64, return_sequences=False)),
    
    # Step C: Classification
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid') # Final risk probability
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("✅ Training Advanced ECG Model (CNN + BiLSTM)...")
model.fit(X_train, y_train, epochs=10, batch_size=128, validation_split=0.2)

model.save("ecg_model_advanced.h5")
print("✅ Advanced ECG Model Saved!")