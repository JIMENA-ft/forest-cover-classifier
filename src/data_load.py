from sklearn.datasets import fetch_covtype
import pandas as pd
import os

def load_covtype(as_frame=True):
    data = fetch_covtype(as_frame=as_frame)
    df = data.frame
    df = df.rename(columns={"Cover_Type": "target"})
    return df

# --- AGREGAR ESTA SECCIÓN ANTES DE GUARDAR EL ARCHIVO ---
output_dir = "data"
# Verifica si la carpeta 'data' existe, y si no existe, la crea
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

if __name__ == "__main__":
    df = load_covtype()
    print(df.shape)
    print(df['target'].value_counts())
    df.to_csv("data/covtype_full.csv", index=False)

