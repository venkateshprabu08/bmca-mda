import pandas as pd
import xml.etree.ElementTree as ET
from collections import defaultdict

HMDB_XML_PATH = "raw/hmdb_metabolites.xml"        # path to HMDB XML
INPUT_CSV_PATH = "raw/metabolite_names.csv"      # your CSV with metabolite names
OUTPUT_CSV_PATH = "metabolites_with_hmdb_2.csv"   # output CSV

# ----- Helpers -----

def normalize(text: str) -> str:
    """Lowercase + strip for robust string matching."""
    return text.strip().lower()


def get_child_text(elem, tag_name):
    """
    Get text of a direct child with given tag_name, ignoring XML namespaces.
    e.g. tag_name='accession', 'name', 'description', 'smiles'
    """
    for child in elem:
        if child.tag.endswith(tag_name):
            return (child.text or "").strip()
    return ""


def get_synonyms(elem):
    """Extract all <synonym> texts under the <synonyms> element."""
    synonyms = []
    for child in elem:
        if child.tag.endswith("synonyms"):
            for syn in child:
                if syn.tag.endswith("synonym") and syn.text:
                    synonyms.append(syn.text.strip())
    return synonyms


def build_hmdb_index(xml_path):
    """
    Parse HMDB XML and build:
      - records: list of dicts with accession, name, description, smiles, synonyms
      - name_index: normalized HMDB name -> list of record indices
      - synonym_index: normalized synonym -> list of record indices
    """
    records = []
    name_index = defaultdict(list)
    synonym_index = defaultdict(list)

    # iterparse to avoid loading full XML tree into memory at once
    for event, elem in ET.iterparse(xml_path, events=("end",)):
        if elem.tag.endswith("metabolite"):
            accession = get_child_text(elem, "accession")
            name = get_child_text(elem, "name")
            description = get_child_text(elem, "description")
            smiles = get_child_text(elem, "smiles")
            synonyms = get_synonyms(elem)

            rec_id = len(records)
            records.append(
                {
                    "accession": accession,
                    "name": name,
                    "description": description,
                    "smiles": smiles,
                    "synonyms": synonyms,
                }
            )

            if name:
                name_index[normalize(name)].append(rec_id)
            for syn in synonyms:
                synonym_index[normalize(syn)].append(rec_id)

            # free memory for this <metabolite> subtree
            elem.clear()

    return records, name_index, synonym_index


def lookup_metabolite(query_name, records, name_index, synonym_index):
    """
    Find best HMDB match for query_name.

    Priority:
      1) exact match on HMDB name
      2) exact match on any synonym
      3) substring match in description

    Returns: (record_dict or None, match_type: 'name'/'synonym'/'description'/'not_found')
    """
    q = normalize(query_name)

    # 1. exact name match
    if q in name_index:
        rec = records[name_index[q][0]]
        return rec, "name"

    # 2. exact synonym match
    if q in synonym_index:
        rec = records[synonym_index[q][0]]
        return rec, "synonym"

    # 3. substring search in description (can be slower for many queries)
    for rec in records:
        desc = rec["description"]
        if desc and q in desc.lower():
            return rec, "description"

    return None, "not_found"


# ----- Main workflow -----

def main():
    # 1. Build HMDB index from XML
    print("Parsing HMDB XML and building index (this may take a few minutes)...")
    records, name_index, synonym_index = build_hmdb_index(HMDB_XML_PATH)
    print(f"Loaded {len(records)} HMDB metabolites.")

    # 2. Read input CSV
    df = pd.read_csv(INPUT_CSV_PATH)

    # Change this if your column name is different
    name_col = "Name"
    if name_col not in df.columns:
        raise ValueError(f"Input CSV must contain a '{name_col}' column.")

    # Prepare columns for results
    hmdb_ids = []
    smiles_list = []
    match_types = []

    # 3. Match each metabolite
    for query_name in df[name_col]:
        rec, match_type = lookup_metabolite(str(query_name), records, name_index, synonym_index)
        if rec is not None:
            hmdb_ids.append(rec["accession"])
            smiles_list.append(rec["smiles"])
        else:
            hmdb_ids.append(None)
            smiles_list.append(None)
        match_types.append(match_type)

    # 4. Add results to dataframe and save
    df["hmdb_id"] = hmdb_ids
    df["smiles"] = smiles_list
    df["match_type"] = match_types

    df.to_csv(OUTPUT_CSV_PATH, index=False)
    print(f"Done. Results written to: {OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()