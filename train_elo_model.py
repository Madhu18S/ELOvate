import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import tensorflow as tf
import pickle

players = pd.read_csv('data/players_with_attributes.csv')
features = ['Attack', 'Block', 'Serve', 'Set', 'Dig', 'Receive']
X = players[features]
y = players['ELO']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
print(f"ELO Model MSE: {mean_squared_error(y_test, rf_model.predict(X_test))}")

with open('elo_model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)

# Approximate Random Forest with TF for TFLite
tf_model = tf.keras.Sequential([
    tf.keras.layers.Dense(64, activation='relu', input_shape=(len(features),)),
    tf.keras.layers.Dense(32, activation='relu'),
    tf.keras.layers.Dense(1)
])
tf_model.compile(optimizer='adam', loss='mse')
tf_model.fit(X_train, y_train, epochs=50, batch_size=16, verbose=0)
converter = tf.lite.TFLiteConverter.from_keras_model(tf_model)
tflite_model = converter.convert()
with open('elo_model.tflite', 'wb') as f:
    f.write(tflite_model)