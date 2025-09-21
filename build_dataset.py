import pandas as pd
import os

input_folder = "extracted_features"
output_file = "training_dataset.csv"

all_rows = []

for file in os.listdir(input_folder):
    if file.endswith(".csv"):
        df = pd.read_csv(os.path.join(input_folder, file))
        
        # Get only SUMMARY row
        summary = df[df["frame"] == "SUMMARY"].copy()
        if summary.empty:
            continue

        # Label videos based on filename (simple rule)
        if "pro" in file.lower():
            summary["label"] = "pro"
        elif "amateur" in file.lower():
            summary["label"] = "amateur"
        else:
            summary["label"] = "unknown"

        all_rows.append(summary)

# Combine
dataset = pd.concat(all_rows, ignore_index=True)

# Keep only useful columns
dataset = dataset[["height_cm","weight_kg","jump_cm",
                   "spike_power_mps","reaction_time_sec","label"]]
#frame,time_sec,height_cm,jump_px,jump_cm,ball_x,ball_y,weight_kg,spike_power_mps,reaction_time_sec

dataset.to_csv(output_file, index=False)
print(f"✅ Training dataset saved as {output_file}")
