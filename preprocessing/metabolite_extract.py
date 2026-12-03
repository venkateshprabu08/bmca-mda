import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from mordred import Calculator, descriptors
import warnings

# ✅ suppress numpy overflow warnings
np.seterr(all="ignore")
warnings.filterwarnings("ignore")

def main():
    input_file = r"D:\project\data-1\metabolite_smiles.csv"   # columns: Name, hmdb_id, smiles
    output_desc = "mordred_descriptors_clean.csv"
    output_fp = "morgan_fingerprints.csv"

    df = pd.read_csv(input_file)

    mols = []
    valid_rows = []

    for i, row in df.iterrows():
        smi = str(row["smiles"])
        mol = Chem.MolFromSmiles(smi)
        if mol:
            mols.append(mol)
            valid_rows.append(row)

    valid_df = pd.DataFrame(valid_rows).reset_index(drop=True)
    print("✅ Valid molecules:", len(mols))

    # ==========================
    # 🔬 Mordred Descriptors (SAFE MODE)
    # ==========================
    calc = Calculator(descriptors, ignore_3D=True)

    desc_df = calc.pandas(mols)

    # convert everything to numeric
    desc_df = desc_df.apply(pd.to_numeric, errors="coerce")

    # replace inf and huge values
    desc_df.replace([np.inf, -np.inf], np.nan, inplace=True)

    # remove unstable descriptors (too large values)
    mask = desc_df.abs().max() < 1e8   # threshold
    desc_df = desc_df.loc[:, mask]

    # fill NaN
    desc_df = desc_df.fillna(0)

    # merge with metadata
    desc_df = pd.concat([valid_df[["Name", "hmdb_id"]], desc_df], axis=1)
    desc_df.to_csv(output_desc, index=False)

    print("✅ Mordred descriptors saved:", output_desc)
    print("✅ Remaining stable descriptors:", desc_df.shape[1] - 2)

    # ==========================
    # 🧬 Morgan Fingerprints
    # ==========================
    fp_list = []
    for mol in mols:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=1024)
        fp_list.append(list(fp))

    fp_df = pd.DataFrame(fp_list)
    fp_df.columns = [f"FP_{i}" for i in range(fp_df.shape[1])]
    fp_df = pd.concat([valid_df[["Name", "hmdb_id"]], fp_df], axis=1)
    fp_df.to_csv(output_fp, index=False)

    print("✅ Morgan fingerprints saved:", output_fp)


if __name__ == "__main__":
    main()
