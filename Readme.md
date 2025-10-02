# 📈 Modelo Econométrico: Optimización y Pronóstico de Portafolio

Este script de Python implementa un **Modelo Econométrico de Optimización de Portafolio** basado en el enfoque de **Media-Varianza (Markowitz)**, complementado con simulaciones de **Monte Carlo** y un análisis de **Correlación** para maximizar las ganancias esperadas bajo un límite de capital.

El modelo está diseñado para ayudar a un inversor a asignar un capital de **$1,000,000 MXN** entre un conjunto de activos de renta variable y deuda que cotizan en `yfinance`.

---

## 🚀 Características Principales

* **Entrada Dinámica de Activos:** Permite al usuario ingresar una lista personalizada de tickers de `yfinance`.
* **Análisis de Correlación:** Genera un **Correlograma** para identificar oportunidades de diversificación (activos de baja correlación).
* **Pronóstico por Monte Carlo (GBM):** Utiliza el Movimiento Browniano Geométrico para proyectar los precios de los activos hasta **Diciembre de 2024** (ajustable) y estimar sus retornos futuros.
* **Optimización de Ganancias (SLSQP):** Resuelve un problema de optimización para encontrar las ponderaciones del portafolio que **maximizan el retorno esperado** bajo restricciones de diversificación (máx. 30% por activo) y presupuesto.
* **Análisis de Estrés (VaR):** Evalúa la robustez del portafolio óptimo calculando métricas de riesgo como el **Value at Risk (VaR)** en escenarios de caídas de mercado.

---

## 📋 Requisitos

Asegúrate de tener instaladas las siguientes librerías de Python. Puedes instalarlas usando `pip`:

```bash
pip install numpy pandas yfinance matplotlib seaborn scipy
````

-----

## ⚙️ Uso del Script

1.  **Guarda el código** como `optimizacion_portafolio.py`.

2.  **Ejecuta el script** desde tu terminal:

    
    optimizacion_portafolio.py
    

3.  **Ingresa los Tickers:** El script te pedirá que ingreses los símbolos de las acciones o ETFs de tu interés (separados por comas), utilizando la nomenclatura de `yfinance` (ejemplo: `AAPL, BBVA, GMXT.MX, NU`).

### Parámetros Configurables (Dentro del código)

| Variable | Descripción | Valor Predeterminado |
| :--- | :--- | :--- |
| `fecha_inicio` | Fecha desde la que se descargan los datos históricos. | `'2020-01-01'` |
| `dias_proyeccion` | Número de días de trading para la simulación Monte Carlo. | `600` (Aproximadamente 2.4 años) |
| `capital_maximo` | Límite presupuestario para la inversión. | `1000000` (MXN) |
| `bounds` | Límite superior para la asignación individual de un activo (ej. `0.30` = 30%). | `(0, 0.30)` |

-----

## 📊 Flujo del Modelo

El script ejecuta los siguientes pasos:

### 1\. Descarga y Limpieza de Datos

Se utiliza `yfinance.download()` para obtener los precios de cierre ajustados (`Adj Close`) desde la fecha de inicio especificada. Se manejan y notifican los tickers con fallos en la descarga.

### 2\. Análisis de Correlación

Se calculan los rendimientos diarios y se genera un mapa de calor (**Correlograma**) para visualizar la relación lineal entre los activos. Los activos con baja correlación son esenciales para reducir el riesgo no sistemático del portafolio.

### 3\. Simulación Monte Carlo

Se aplica el modelo de **Movimiento Browniano Geométrico (GBM)** a cada activo, utilizando la media ($\mu$) y desviación estándar ($\sigma$) histórica de sus rendimientos diarios.

  * Se simulan miles de trayectorias de precios para pronosticar un **Precio Esperado** para finales de 2024 (o el horizonte establecido).
  * La gráfica muestra las trayectorias simuladas y el precio promedio esperado.

### 4\. Optimización de Portafolio

Se utiliza la función `scipy.optimize.minimize` (método **SLSQP**) para encontrar la combinación de pesos ($w_i$) que maximiza el retorno esperado del portafolio ($\mathbb{E}[R_p]$), sujeto a:

$$
\sum_{i} w_i = 1 \\
0 \leq w_i \leq 0.30 \quad (\text{Restricción de Diversificación})
$$El resultado es la **Asignación Óptima de Capital** en pesos y monto ($MXN$) para el capital de $1,000,000.

### 5\. Análisis de Estrés y Riesgo

Se evalúa el portafolio optimizado calculando métricas críticas:

* **Value at Risk (VaR 95% y 99%):** Estima la pérdida máxima que el portafolio podría sufrir en un día con una confianza del 95% y 99%.
* **Impacto de Caídas:** Simula la pérdida de capital ante escenarios de caída generalizada del mercado (e.g., -10%, -20%).

-----

## 🛑 Advertencia

Este modelo se basa en **datos históricos** y asume que el comportamiento futuro de los activos puede ser modelado por una distribución log-normal (GBM). Las proyecciones y optimizaciones son estimaciones teóricas. La inversión en mercados financieros conlleva riesgos y las pérdidas pueden exceder la inversión inicial.
