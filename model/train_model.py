import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Conv1D, Dropout
import joblib
import os

df = pd.read_csv("../data/weather_forecast_data.csv")
df.columns = df.columns.str.strip().str.lower()

df['rain'] = df['rain'].map({'rain': 1, 'no rain': 0})

if 'rainfall' not in df.columns:
    df['rainfall'] = df['rain'] * np.random.uniform(0, 10, size=len(df))

features = ['temperature', 'humidity', 'pressure', 'wind_speed', 'rain', 'rainfall']
df = df[features]

train_size = int(len(df) * 0.8)
train = df[:train_size]

scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train)

os.makedirs("../saved", exist_ok=True)
joblib.dump(scaler, "../saved/scaler.pkl")

time_steps = 10

def create_dataset(data):
    X, y1, y2, y3 = [], [], [], []
    for i in range(time_steps, len(data)):
        X.append(data[i-time_steps:i])
        y1.append(data[i][0])
        y2.append(data[i][4])
        y3.append(data[i][5])
    return np.array(X), np.array(y1), np.array(y2), np.array(y3)

X, y_temp, y_rain, y_rainfall = create_dataset(train_scaled)

inputs = Input(shape=(X.shape[1], X.shape[2]))
x = Conv1D(64, 1, activation='relu')(inputs)
x = LSTM(64, return_sequences=True)(x)
x = tf.keras.layers.GlobalAveragePooling1D()(x)
x = Dropout(0.2)(x)

out1 = Dense(1, name="temp")(x)
out2 = Dense(1, activation='sigmoid', name="rain")(x)
out3 = Dense(1, name="rainfall")(x)

model = Model(inputs, [out1, out2, out3])

model.compile(
    optimizer='adam',
    loss={'temp': 'mse', 'rain': 'binary_crossentropy', 'rainfall': 'mse'}
)

model.fit(X, {'temp': y_temp, 'rain': y_rain, 'rainfall': y_rainfall},
          epochs=30, batch_size=32)

model.save("../saved/weather_model.h5")

print("✅ Model trained successfully")