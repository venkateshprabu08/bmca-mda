import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

input_file = "merged_metabolite_features.csv"
output_file = "metabolite_similarity.csv"

print("📥 Loading merged features...")
X = pd.read_csv(input_file)

print("Total metabolites:", X.shape[0])
print("Total features:", X.shape[1])

# convert to numeric
X = X.apply(pd.to_numeric, errors="coerce")
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(0, inplace=True)

print("⚙️ Z-score normalization...")
scaler = StandardScaler()
X_norm = scaler.fit_transform(X)

print("🧮 Computing cosine similarity...")
sim_matrix = cosine_similarity(X_norm)

print("✅ Similarity matrix shape:", sim_matrix.shape)

np.savetxt(output_file, sim_matrix, delimiter=",")
print("💾 Saved:", output_file)
