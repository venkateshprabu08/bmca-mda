import pandas as pd

desc_file = "mordred_descriptors_clean.csv"
fp_file = "morgan_fingerprints.csv"
output_file = "merged_metabolite_features.csv"

print("📥 Loading descriptor file...")
desc_df = pd.read_csv(desc_file)

print("📥 Loading fingerprint file...")
fp_df = pd.read_csv(fp_file)

print("Descriptor rows:", desc_df.shape[0])
print("Fingerprint rows:", fp_df.shape[0])

# ❗ Remove Name and hmdb_id columns
desc_features = desc_df.iloc[:, 2:]   # drop first 2 columns
fp_features = fp_df.iloc[:, 2:] if fp_df.shape[1] > 2 else fp_df.iloc[:, 1:]

print("Descriptor features shape:", desc_features.shape)
print("Fingerprint features shape:", fp_features.shape)

# ❗ Force same number of rows (important)
min_rows = min(len(desc_features), len(fp_features))
desc_features = desc_features.iloc[:min_rows, :]
fp_features = fp_features.iloc[:min_rows, :]

print("Final rows used:", min_rows)

# 🔗 Merge horizontally (column-wise)
merged_features = pd.concat([desc_features.reset_index(drop=True),
                             fp_features.reset_index(drop=True)], axis=1)

print("✅ Final merged shape:", merged_features.shape)

merged_features.to_csv(output_file, index=False)
print("💾 Saved:", output_file)
