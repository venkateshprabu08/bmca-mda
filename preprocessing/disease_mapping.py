import pandas as pd
from lxml import etree

# =========================
# FILE PATHS (CHANGE THESE)
# =========================
MESH_XML = "raw/desc2025.xml"  # MeSH descriptors, download from nlm.nih.gov
DISEASE_CSV = "raw/Disease_Data.csv"

OUTPUT_FILE = "disease_mesh_tree_numbers.csv"

# =========================
# STEP 1: PARSE MeSH XML
# =========================
print("Parsing MeSH XML...")

tree = etree.parse(MESH_XML)
root = tree.getroot()

mesh_id_to_tree = {}
mesh_name_to_tree = {}

for descriptor in root.findall("DescriptorRecord"):
    
    mesh_id = descriptor.findtext("DescriptorUI")
    name = descriptor.findtext("DescriptorName/String")

    tree_numbers = descriptor.findall("TreeNumberList/TreeNumber")
    tree_list = [t.text for t in tree_numbers]

    if mesh_id:
        mesh_id_to_tree[mesh_id] = tree_list
    
    if name:
        mesh_name_to_tree[name.lower().strip()] = tree_list

print("Total MeSH records loaded:", len(mesh_id_to_tree))

# =========================
# STEP 2: LOAD YOUR DISEASE CSV
# =========================
print("Loading disease list...")

df = pd.read_csv(DISEASE_CSV)

df["disease_name"] = df["disease_name"].astype(str).str.lower().str.strip()
df["disease_id"] = df["disease_id"].astype(str).str.strip()

# =========================
# STEP 3: EXTRACT TREE NUMBERS
# =========================
results = []

for _, row in df.iterrows():
    name = row["disease_name"]
    did = row["disease_id"]

    tree_nums = []

    # match by MeSH ID first
    if did in mesh_id_to_tree:
        tree_nums = mesh_id_to_tree[did]

    # fallback: match by name
    elif name in mesh_name_to_tree:
        tree_nums = mesh_name_to_tree[name]

    results.append({
        "disease_name": row["disease_name"],
        "disease_id": row["disease_id"],
        "mesh_tree_numbers": "; ".join(tree_nums) if tree_nums else ""
    })

# =========================
# STEP 4: SAVE OUTPUT
# =========================
out_df = pd.DataFrame(results)
out_df.to_csv(OUTPUT_FILE, index=False)

print("\n===== DONE =====")
print("Output saved:", OUTPUT_FILE)
