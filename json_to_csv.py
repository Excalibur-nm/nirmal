import json
import os
import glob
import pandas as pd

# Folder containing JSON files
json_folder = r"C:\Users\janih\ccc-web\nirmal\json"   # change if needed

# Output directories
merged_json_dir = r"C:\Users\janih\ccc-web\nirmal\merged_json"
final_csv_dir   = r"C:\Users\janih\ccc-web\nirmal\final_csv"

# Create output directories if they don't exist
os.makedirs(merged_json_dir, exist_ok=True)
os.makedirs(final_csv_dir,   exist_ok=True)

if not os.path.isdir(json_folder):
    raise NotADirectoryError(f"Folder not found: {json_folder!r}")

json_files = glob.glob(os.path.join(json_folder, "*.json"))

if not json_files:
    raise FileNotFoundError(f"No .json files found in: {json_folder!r}")

merged_data = []

for filepath in json_files:
    with open(filepath, "r", encoding="utf-8") as f:
        content = json.load(f)

    if isinstance(content, list):
        merged_data.extend(content)
    elif isinstance(content, dict):
        merged_data.append(content)
    else:
        print(f"Warning: Unexpected format in {filepath}, skipping.")

# Save merged JSON to nirmal/merged_json/merged_output.json
merged_json_path = os.path.join(merged_json_dir, "merged_output.json")
with open(merged_json_path, "w", encoding="utf-8") as f:
    json.dump(merged_data, f, indent=2, ensure_ascii=False)
print(f"Merged JSON saved: {merged_json_path}")

# Flatten JSON properly
df = pd.json_normalize(merged_data)

# Convert list values to comma-separated strings
df = df.map(lambda x: ", ".join(map(str, x)) if isinstance(x, list) else x)

# Fill empty values
df = df.fillna("")

# Save final CSV to nirmal/final_csv/merged_output.csv
csv_output_path = os.path.join(final_csv_dir, "merged_output.csv")
df.to_csv(csv_output_path, index=False, encoding="utf-8-sig")

print(f"CSV created: {csv_output_path}")
print(df.head().to_string())