from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# =====================================
# 1. CREAR LA API
# =====================================
app = FastAPI(
    title="API Prediccion de Temperatura",
    description="API que predice la temperatura de un servidor segun sus horas de funcionamiento",
    version="1.0"
)

# =====================================
# 2. CARGAR EL MODELO ENTRENADO
# =====================================
modelo = joblib.load("modelo_temperatura.pkl")
print("Modelo entrenado cargado correctamente")

# =====================================
# 3. DEFINIR LOS DATOS DE ENTRADA
# =====================================
class DatosEntrada(BaseModel):
    horas: float

# =====================================
# 4. RUTA PRINCIPAL
# =====================================
@app.get("/")
def inicio():
    return {"mensaje": "API de prediccion de temperatura funcionando"}

# =====================================
# 5. RUTA DE PREDICCION
# =====================================
@app.post("/predecir")
def predecir(datos: DatosEntrada):
    entrada = pd.DataFrame({"horas": [datos.horas]})
    prediccion = modelo.predict(entrada)[0]
    return {
        "horas": datos.horas,
        "temperatura_estimada": round(float(prediccion), 2)
    }
