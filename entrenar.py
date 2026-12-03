import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# =====================================
# 1. DATOS DE ENTRENAMIENTO
# =====================================
datos = {
    "horas": [1, 2, 3, 4, 5, 6, 7, 8],
    "temperatura": [25, 28, 31, 35, 38, 42, 45, 49]
}
df = pd.DataFrame(datos)
print("DATOS DE ENTRENAMIENTO")
print(df)

# =====================================
# 2. IDENTIFICACION DE VARIABLES (Actividad 1)
# =====================================
X = df[["horas"]]        # X: tiempo de funcionamiento (variable independiente)
y = df["temperatura"]    # Y: temperatura en °C (variable dependiente)

# =====================================
# 3. CREAR Y 4. ENTRENAR EL MODELO (Actividades 3 y 4)
# =====================================
modelo = LinearRegression()
modelo.fit(X, y)
print("\nPendiente (coeficiente):", round(modelo.coef_[0], 4))
print("Intercepto:", round(modelo.intercept_, 4))

# =====================================
# 5. PREDICCION DE PRUEBA (Actividad 6)
# =====================================
nuevo = pd.DataFrame({"horas": [10]})
prediccion = modelo.predict(nuevo)[0]
print("\nPrediccion para 10 horas:", round(prediccion, 2), "°C")

# =====================================
# 6. EVALUACION DEL MODELO (Actividad 5)
# =====================================
y_pred = modelo.predict(X)
print("R2:", round(r2_score(y, y_pred), 4))
print("MAE:", round(mean_absolute_error(y, y_pred), 4))

# =====================================
# 7. GRAFICA DE DISPERSION (Actividad 2)
# =====================================
plt.scatter(df["horas"], df["temperatura"], label="Datos reales")
plt.plot(df["horas"], y_pred, color="red", label="Modelo")
plt.xlabel("Tiempo de funcionamiento (horas)")
plt.ylabel("Temperatura (°C)")
plt.title("Regresion lineal: horas vs temperatura")
plt.legend()
plt.grid(True)
plt.savefig("grafica_temperatura.png")   # guarda la imagen para el informe
plt.show()   # cierra la ventana para continuar

# =====================================
# 8. GUARDAR EL MODELO ENTRENADO
# =====================================
joblib.dump(modelo, "modelo_temperatura.pkl")
print("\nModelo guardado como modelo_temperatura.pkl")
