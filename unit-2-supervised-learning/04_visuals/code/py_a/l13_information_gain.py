import numpy as np, pandas as pd

df = pd.read_csv("play_tennis.csv")         # 14 days, Mitchell (1997) Table 3.2

def H(labels):                              # entropy of a column of Yes/No
    p = labels.value_counts(normalize=True)
    return -(p * np.log2(p)).sum()

root = H(df["Play"])
print(f"H(root) = {root:.3f}")
for f in ["Outlook", "Temperature", "Humidity", "Wind"]:
    rest = sum(len(g) / len(df) * H(g["Play"]) for _, g in df.groupby(f))
    print(f"IG({f}) = {root - rest:.3f}")
