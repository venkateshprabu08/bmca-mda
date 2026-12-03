import pandas as pd
import numpy as np

# =========================
# PARAMETERS
# =========================
TREE_FILE = "disease_mesh_tree_numbers.xlsx"  # your file
ALPHA = 0.5                       # decay factor (Ref[39])

# =========================
# STEP 1: LOAD TREE DATA
# =========================
df = pd.read_excel(TREE_FILE)

df["disease_name"] = df["disease_name"].astype(str).str.lower().str.strip()

disease_list = df["disease_name"].tolist()

disease_to_tree = {}

for _, row in df.iterrows():
    trees = str(row["mesh_tree_numbers"]).split(";")
    trees = [t.strip() for t in trees if t.strip()]
    disease_to_tree[row["disease_name"]] = trees

print("Total diseases:", len(disease_to_tree))

# =========================
# STEP 2: BUILD DAG NODES FOR EACH DISEASE
# =========================
def get_all_nodes(tree_numbers):
    nodes = set()
    for t in tree_numbers:
        parts = t.split(".")
        for i in range(1, len(parts) + 1):
            nodes.add(".".join(parts[:i]))
    return nodes

# =========================
# STEP 3: BUILD PARENT → CHILD RELATIONSHIP
# =========================
def build_edges(tree_numbers):
    edges = {}
    for t in tree_numbers:
        parts = t.split(".")
        for i in range(len(parts)-1, 0, -1):
            child = ".".join(parts[:i+1])
            parent = ".".join(parts[:i])
            edges.setdefault(parent, []).append(child)
    return edges

# =========================
# STEP 4: COMPUTE DA(t) USING REF[39 MAX RULE
# =========================
def compute_DA(disease):
    trees = disease_to_tree[disease]
    
    nodes = get_all_nodes(trees)
    edges = build_edges(trees)

    DA = {}

    # initialize disease node contribution = 1
    for t in trees:
        DA[t] = 1.0

    # propagate contributions upward
    # sort nodes by depth descending (bottom → top)
    sorted_nodes = sorted(nodes, key=lambda x: len(x.split(".")), reverse=True)

    for node in sorted_nodes:
        if node in edges:
            for child in edges[node]:
                if child in DA:
                    value = ALPHA * DA[child]
                    if node in DA:
                        DA[node] = max(DA[node], value)
                    else:
                        DA[node] = value

    return DA

# =========================
# STEP 5: SEMANTIC VALUE DV(A)
# =========================
DA_cache = {}
DV = {}

for d in disease_list:
    DA_cache[d] = compute_DA(d)
    DV[d] = sum(DA_cache[d].values())

# =========================
# STEP 6: SEMANTIC SIMILARITY S(A,B) (Ref[39)
# =========================
def semantic_similarity(d1, d2):
    DA = DA_cache[d1]
    DB = DA_cache[d2]
    
    common_nodes = set(DA.keys()) & set(DB.keys())
    
    if len(common_nodes) == 0:
        return 0.0
    
    numerator = 0
    for t in common_nodes:
        numerator += DA[t] + DB[t]
    
    return numerator / (DV[d1] + DV[d2])

# =========================
# STEP 7: BUILD SIMILARITY MATRIX
# =========================
n = len(disease_list)
sem_matrix = np.zeros((n, n))

for i in range(n):
    for j in range(n):
        sem_matrix[i][j] = semantic_similarity(disease_list[i], disease_list[j])

df_sem = pd.DataFrame(sem_matrix, index=disease_list, columns=disease_list)
df_sem.to_csv("disease_semantic_similarity_ref39.csv")

print("✅ Ref[39 semantic similarity matrix saved!")
