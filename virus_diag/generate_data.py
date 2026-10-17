"""À lancer UNE SEULE FOIS pour créer data/patient_data.csv."""
import os

from sklearn.datasets import load_breast_cancer

os.makedirs("data", exist_ok=True)

df = load_breast_cancer(as_frame=True).frame.copy()
df["target"] = 1 - df["target"]   # 1 = Infecté (malin), 0 = Sain (bénin)
df.to_csv("data/patient_data.csv", index=False)

print("Fichier créé :", df.shape, "- infectés :", int(df["target"].sum()))
