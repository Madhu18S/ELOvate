import pandas as pd
import joblib

# Load model + scaler
model = joblib.load("volleyball_model.pkl")
scaler = joblib.load("scaler.pkl")

# Example: load one summary row from new video
df = pd.read_csv("extracted_features/pro5.csv")
summary = df[df["frame"]=="SUMMARY"]

X_new = summary[["height_cm","weight_kg","jump_cm","spike_power_mps","reaction_time_sec"]]
X_new_scaled = scaler.transform(X_new)

prediction = model.predict(X_new_scaled)
print("🎯 Predicted class:", prediction[0])