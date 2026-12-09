import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Meredith Aguirre NC = 0013
# Ejercicio No 2: Agrupación de campañas publicitarias en redes sociales
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)
# Datos de las 12 campañas publicitarias
datos_campanas = {
    "Campana_ID": [f"MKT-{i:03d}" for i in range(1, 13)],
    "Presupuesto_USD": [100, 120, 110, 150, 2500, 2800, 2600, 2900, 800, 850, 900, 780,],
    "Clics_Obtenidos": [ 120, 140, 130, 160, 4500, 4900, 4700, 5100, 1100, 1200, 1150, 1050,],
    "Red_Social": ["TikTok","Instagram","Facebook","TikTok","Google Ads","LinkedIn","Google Ads","YouTube","Instagram","Facebook","Instagram","TikTok",],
}
df = pd.DataFrame(datos_campanas)
df.to_csv("datos/campanas_publicitarias.csv", index=False)
print("--- DATOS ORIGINALES DE CAMPAÑAS ---")
print(df.head(6))
# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Presupuesto_USD", "Clics_Obtenidos"]]
# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)
# Definimos 3 grupos (clusters) de campañas
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
# Entrenamos el modelo y asignamos cada campaña a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)
print("\n--- CAMPAÑAS AGRUPADAS POR EL MODELO ---")
print(df[["Campana_ID", "Presupuesto_USD", "Clics_Obtenidos", "Segmento"]])
# Diccionario de acciones estratégicas según el clúster asignado por K-Means (random_state=42):
# Clúster 0: Presupuesto bajo (100-150 USD) y clics bajos (120-160)
# Clúster 1: Presupuesto alto (2500-2900 USD) y clics altos (4500-5100)
# Clúster 2: Presupuesto medio (780-900 USD) y clics medios (1050-1200)
catalogo_estrategias = {
    0: "Campaña de Prueba / Bajo Alcance: Optimizar segmentación y creatividades antes de escalar",
    1: "Campaña de Alto Rendimiento: Mantener inversión y escalar audiencia similar (Lookalike)",
    2: "Campaña en Crecimiento: Realizar pruebas A/B y aumentar presupuesto gradualmente",
}
# Mapeamos la estrategia según el segmento asignado
df["Estrategia_Recomendada"] = df["Segmento"].map(catalogo_estrategias)

print("\n--- SISTEMA DE RECOMENDACIÓN DE CAMPAÑAS ACTIVO ---")
for _, fila in df.iterrows():
  print(
      f"Campaña {fila['Campana_ID']} ({fila['Red_Social']} - Grupo"
      f" {fila['Segmento']}) -> Acción: {fila['Estrategia_Recomendada']}"
  )
# Visualización de los clústeres
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Presupuesto_USD",
    y="Clics_Obtenidos",
    hue="Segmento",
    palette="viridis",
    s=150,
)
plt.title(
    "Agrupación de Campañas Publicitarias en Redes Sociales", fontsize=14
)
plt.xlabel("Presupuesto Invertido ($ USD)", fontsize=11)
plt.ylabel("Clics Obtenidos", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print("Meredith Aguirre NC = 0013")