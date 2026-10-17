import pandas as pd

from app.api import DiagnosticAPI

api = DiagnosticAPI()
df = pd.read_csv("data/patient_data.csv")

i = int(input(f"Numéro du patient (0 à {len(df) - 1}) : "))
patient = df.drop(columns="target").iloc[i].tolist()

print("Diagnostic :", api.diagnose(patient))
print("Réalité    :", "Infecté" if df["target"].iloc[i] == 1 else "Sain")
