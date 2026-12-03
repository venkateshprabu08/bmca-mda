import numpy as np
import pandas as pd

# ---------- GIP KERNEL ----------
def getGosiR(association):
    nc = association.shape[0]
    summ = 0
    for i in range(nc):
        x_norm = np.linalg.norm(association[i, :])
        x_norm = np.square(x_norm)
        summ += x_norm
    r = summ / nc
    return r


def GIP_kernel(association):
    nc = association.shape[0]
    matrix = np.zeros((nc, nc))
    r = getGosiR(association)

    for i in range(nc):
        for j in range(nc):
            temp_up = np.square(
                np.linalg.norm(association[i, :] - association[j, :])
            )
            if r == 0:
                matrix[i][j] = 0
            elif i == j:
                matrix[i][j] = 1
            else:
                matrix[i][j] = np.exp(-temp_up / r)

    return matrix


# ---------- INFORMATION ENTROPY SIMILARITY ----------
def entropy_of_set(indices, freq, N):
    H = 0.0
    for idx in indices:
        p = freq[idx] / N
        if p > 0:
            H -= p * np.log2(p)
    return H


def information_entropy_similarity(association):
    n = association.shape[0]
    sim_matrix = np.zeros((n, n))

    freq = np.sum(association, axis=0)
    N = np.sum(freq)

    interaction_sets = [
        np.where(association[i] == 1)[0] for i in range(n)
    ]

    entropies = [
        entropy_of_set(interaction_sets[i], freq, N)
        for i in range(n)
    ]

    for i in range(n):
        for j in range(n):
            if i == j:
                sim_matrix[i][j] = 1.0
                continue

            common = np.intersect1d(
                interaction_sets[i],
                interaction_sets[j]
            )

            if len(common) == 0:
                continue

            H_common = entropy_of_set(common, freq, N)
            denom = entropies[i] + entropies[j]

            if denom > 0:
                sim_matrix[i][j] = (2 * H_common) / denom

    return sim_matrix


# ---------- MAIN (DISEASE SIMILARITY) ----------
M_D = pd.read_csv("M_D.csv", index_col=0)

# 🔥 transpose matrix for disease similarity
D_M = M_D.T  

disease_gip = GIP_kernel(D_M.to_numpy())
disease_ies = information_entropy_similarity(D_M.to_numpy())

df_gip = pd.DataFrame(disease_gip, index=D_M.index, columns=D_M.index)
df_ies = pd.DataFrame(disease_ies, index=D_M.index, columns=D_M.index)

df_gip.to_csv("disease_GIP_similarity_1.csv")
df_ies.to_csv("disease_information_entropy_similarity_1.csv")

print("Saved disease similarity CSV files")
