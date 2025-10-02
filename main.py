#IUITN.MX, BBVA, DEUDAOPB1.MX, GMXT.MX, SOXX, AGQ, MEXX, SPXL
import numpy as np
import pandas as pd
import yfinance as yf
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.optimize import minimize
import os
import sys

def obtener_tickers_usuario():
    """Solicita al usuario que ingrese los tickers separados por comas"""
    print("\n" + "="*70)
    print("INGRESO DE ACCIONES PARA ANÁLISIS")
    print("="*70)
    print("Ejemplos de formato:")
    print("  - BBVA, NU, AGQ")
    print("  - AAPL, TSLA, MSFT, GOOGL")
    print("  - MEXTRAC09.MX, VESTA.MX, GMXT.MX")
    print("\nIngresa los tickers separados por comas:")
    
    while True:
        try:
            input_str = input("Tickers: ").strip()
            if not input_str:
                print("Por favor ingresa al menos un ticker.")
                continue
                
            # Dividir por comas y limpiar espacios
            tickers = [ticker.strip().upper() for ticker in input_str.split(',')]
            tickers = [ticker for ticker in tickers if ticker]  # Eliminar vacíos
            
            if not tickers:
                print("No se detectaron tickers válidos. Intenta nuevamente.")
                continue
                
            print(f"\nTickers ingresados: {tickers}")
            confirmacion = input("¿Son correctos estos tickers? (s/n): ").strip().lower()
            
            if confirmacion in ['s', 'si', 'sí', 'y', 'yes']:
                return tickers
            else:
                print("Vamos a intentarlo de nuevo...")
                
        except Exception as e:
            print(f"Error al procesar los tickers: {e}")
            print("Por favor intenta nuevamente.")

def descargar_datos(tickers, fecha_inicio='2020-01-01'):
    """Descarga datos históricos de yfinance"""
    print(f"\nDescargando datos históricos para {len(tickers)} activos...")
    
    try:
        datos = yf.download(tickers, start=fecha_inicio, end='2024-12-31', auto_adjust=False, progress=False)
        
        # Verificar la estructura de los datos descargados
        print(f"Estructura de datos recibida: {type(datos)}")
        
        # Manejar diferentes estructuras de datos
        if isinstance(datos, pd.DataFrame):
            if 'Adj Close' in datos.columns:
                datos_final = datos['Adj Close']
            elif 'Close' in datos.columns:
                print("Usando 'Close' en lugar de 'Adj Close'")
                datos_final = datos['Close']
            else:
                datos_final = datos
        else:
            # Si es un panel de datos
            if hasattr(datos, 'columns'):
                if 'Adj Close' in datos.columns:
                    datos_final = datos['Adj Close']
                else:
                    datos_final = datos['Close'] if 'Close' in datos.columns else datos
            else:
                datos_final = datos
                
        datos_limpios = datos_final.dropna(axis=1, how='all')
        
        # Verificar qué tickers se descargaron correctamente
        tickers_descargados = list(datos_limpios.columns)
        tickers_fallados = set(tickers) - set(tickers_descargados)
        
        if tickers_fallados:
            print(f"\nNo se pudieron descargar los siguientes tickers: {list(tickers_fallados)}")
            print("Posibles causas:")
            print("  - Ticker incorrecto o no existe")
            print("  - Problemas de conexión")
            print("  - El activo no cotiza en el período seleccionado")
        
        if datos_limpios.empty:
            print("Error: No se pudieron descargar datos para ningún ticker")
            return pd.DataFrame()
            
        print(f"✅ Datos descargados exitosamente para {len(datos_limpios.columns)} de {len(tickers)} activos")
        return datos_limpios
        
    except Exception as e:
        print(f"Error en la descarga de datos: {e}")
        return pd.DataFrame()


def analizar_correlaciones(datos):
    """Analiza correlaciones entre activos y genera correlograma"""
    print("\n--- ANÁLISIS DE CORRELACIONES ---")
    
    if datos.empty:
        print("Error: No hay datos para analizar")
        return None, None
    
    print(f"Activos disponibles: {list(datos.columns)}")
    print(f"Período de datos: {datos.index[0]} a {datos.index[-1]}")
    print(f"Número de observaciones: {len(datos)}")
    
    rendimientos = datos.pct_change().dropna()
    
    activos_validos = rendimientos.columns[rendimientos.count() > 50]
    rendimientos = rendimientos[activos_validos]
    
    if rendimientos.empty:
        print("Error: No hay suficientes datos para calcular correlaciones")
        return None, None
    
    # Matriz de correlación
    matriz_correlacion = rendimientos.corr()
    
    # Visualizar matriz de correlación (guardar en archivo)
    try:
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(matriz_correlacion, dtype=bool))
        sns.heatmap(matriz_correlacion, annot=True, cmap='coolwarm', center=0,
                    fmt='.2f', linewidths=0.5, cbar_kws={'label': 'Coeficiente de Correlación'},
                    mask=mask)
        plt.title('MATRIZ DE CORRELACIÓN - PORTAFOLIO COMPLETO', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Guardar gráfico en lugar de mostrarlo
        filename = "matriz_correlacion.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Matriz de correlación guardada como: {filename}")
        
    except Exception as e:
        print(f"No se pudo generar la matriz de correlación: {e}")
    
    # Identificar activos con baja correlación (diversificación)
    correlaciones_promedio = matriz_correlacion.mean().sort_values()
    print("\nActivos con menor correlación promedio (mejor diversificación):")
    print(correlaciones_promedio.head(6))
    
    return rendimientos, matriz_correlacion

def simulacion_monte_carlo(precio_actual, mu_diario, sigma_diario, dias_proyeccion=600, n_simulaciones=10000):
    """
    Simulación Monte Carlo para predecir precios futuros usando GBM
    """
    # Parámetros para la proyección hasta octubre 2025
    dt = 1  # paso diario
    precios_simulados = np.zeros((dias_proyeccion, n_simulaciones))
    precios_simulados[0] = precio_actual
    
    for t in range(1, dias_proyeccion):
        # Movimiento Browniano Geométrico: dS = μSdt + σSdW
        z = np.random.standard_normal(n_simulaciones)
        precios_simulados[t] = precios_simulados[t-1] * np.exp(
            (mu_diario - 0.5 * sigma_diario**2) * dt + sigma_diario * np.sqrt(dt) * z
        )
    
    return precios_simulados

def pronosticar_portafolio(datos, dias_proyeccion=600):
    """Pronostica precios futuros para todo el portafolio usando Monte Carlo"""
    print("\n--- SIMULACIÓN MONTE CARLO - PRONÓSTICO OCTUBRE 2025 ---")
    
    if datos.empty:
        print("Error: No hay datos para pronosticar")
        return {}
    
    rendimientos = datos.pct_change().dropna()
    pronosticos = {}
    
    # Determinar cuántos activos mostrar (máximo 9 para la cuadrícula)
    n_activos_mostrar = min(9, len(datos.columns))
    activos_a_mostrar = datos.columns[:n_activos_mostrar]
    
    try:
        plt.figure(figsize=(15, 12))
        
        for i, activo in enumerate(activos_a_mostrar):
            try:
                # Calcular parámetros históricos
                rend_activo = rendimientos[activo].dropna()
                if len(rend_activo) < 50:
                    print(f"Saltando {activo}: datos insuficientes")
                    continue
                    
                mu_diario = rend_activo.mean()
                sigma_diario = rend_activo.std()
                precio_actual = datos[activo].iloc[-1]
                
                # Simulación Monte Carlo
                precios_futuros = simulacion_monte_carlo(precio_actual, mu_diario, sigma_diario, dias_proyeccion, 5000)
                
                # Estadísticas de las simulaciones
                precio_medio_final = np.mean(precios_futuros[-1])
                precio_percentil_5 = np.percentile(precios_futuros[-1], 5)
                precio_percentil_95 = np.percentile(precios_futuros[-1], 95)
                
                pronosticos[activo] = {
                    'precio_actual': precio_actual,
                    'precio_pronosticado': precio_medio_final,
                    'retorno_esperado': (precio_medio_final / precio_actual - 1) * 100,
                    'intervalo_confianza': (precio_percentil_5, precio_percentil_95),
                    'volatilidad': sigma_diario
                }
                
                # Gráfico de algunas simulaciones
                filas = (n_activos_mostrar + 2) // 3
                plt.subplot(filas, 3, i+1)
                
                # Mostrar 10 trayectorias aleatorias
                for j in range(min(10, precios_futuros.shape[1])):
                    plt.plot(precios_futuros[:, j], alpha=0.3, color='blue', linewidth=0.5)
                
                plt.plot(np.mean(precios_futuros, axis=1), color='red', linewidth=2, label='Media')
                plt.axhline(y=precio_actual, color='green', linestyle='--', alpha=0.7, label='Actual')
                plt.title(f'{activo}', fontsize=10)
                plt.xlabel('Días')
                plt.ylabel('Precio')
                plt.legend(fontsize=6)
                plt.grid(True, alpha=0.3)
                
                print(f"{activo:15}: Actual ${precio_actual:8.2f} → Pronóstico ${precio_medio_final:8.2f} "
                      f"({pronosticos[activo]['retorno_esperado']:6.1f}%) | Vol: {sigma_diario*100:.1f}%")
                      
            except Exception as e:
                print(f"Error procesando {activo}: {str(e)}")
                continue
        
        plt.suptitle('SIMULACIONES MONTE CARLO - TRAYECTORIAS DE PRECIOS HASTA OCTUBRE 2025', 
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        # Guardar gráfico en lugar de mostrarlo
        filename = "simulaciones_monte_carlo.png"
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Gráfico de simulaciones Monte Carlo guardado como: {filename}")
        
    except Exception as e:
        print(f"No se pudieron generar los gráficos de Monte Carlo: {e}")
    
    return pronosticos

# =============================================================================
# OPTIMIZACIÓN DE PORTAFOLIO - MAXIMIZAR GANANCIAS
# =============================================================================

def optimizar_portafolio(rendimientos, pronosticos, capital_maximo=1000000):
    """Optimiza la asignación de capital para maximizar ganancias esperadas"""
    print("\n--- OPTIMIZACIÓN DE PORTAFOLIO ---")
    
    if rendimientos is None or rendimientos.empty:
        print("Error: No hay datos de rendimientos para optimizar")
        return None, None
    
    activos = rendimientos.columns.tolist()
    n_activos = len(activos)
    
    print(f"Activos considerados en la optimización: {activos}")
    
    # Retornos esperados anualizados
    retornos_esperados = []
    for activo in activos:
        if activo in pronosticos:
            # Usar pronóstico Monte Carlo
            retorno_esperado = pronosticos[activo]['retorno_esperado'] / 100
        else:
            # Usar retorno histórico anualizado
            retorno_esperado = rendimientos[activo].mean() * 252
        retornos_esperados.append(retorno_esperado)
    
    retornos_esperados = np.array(retornos_esperados)
    
    # Matriz de covarianza anualizada
    matriz_covarianza = rendimientos.cov() * 252
    
    # Función objetivo: Maximizar retorno esperado
    def objetivo(pesos):
        return -np.sum(pesos * retornos_esperados)
    
    # Restricciones
    constraints = (
        {'type': 'eq', 'fun': lambda x: np.sum(x) - 1},  # Suma de pesos = 1
    )
    
    # Límites (no short selling, máximo 30% por activo para diversificación)
    bounds = tuple((0, 0.30) for _ in range(n_activos))
    
    # Pesos iniciales (iguales)
    pesos_iniciales = np.array([1/n_activos] * n_activos)
    
    try:
        # Optimización
        resultado = minimize(objetivo, pesos_iniciales, method='SLSQP',
                            bounds=bounds, constraints=constraints)
        
        if not resultado.success:
            print(f"Advertencia en optimización: {resultado.message}")
            # Usar pesos iguales como fallback
            pesos_optimizados = pesos_iniciales
        else:
            pesos_optimizados = resultado.x
            
        retorno_esperado_portafolio = -resultado.fun
        
        # Calcular asignación de capital
        asignacion_capital = pesos_optimizados * capital_maximo
        
        # Mostrar resultados
        print(f"\nRETORNO ESPERADO ANUALIZADO DEL PORTAFOLIO: {retorno_esperado_portafolio*100:.2f}%")
        print("\nASIGNACIÓN ÓPTIMA DE CAPITAL:")
        print("-" * 60)
        
        for i, activo in enumerate(activos):
            if pesos_optimizados[i] > 0.001:  # Mostrar asignaciones > 0.1%
                retorno_activo = retornos_esperados[i] * 100
                print(f"{activo:15} : {pesos_optimizados[i]*100:6.2f}% → ${asignacion_capital[i]:>10,.0f} | Retorno: {retorno_activo:6.1f}%")
        
        capital_total_asignado = np.sum(asignacion_capital)
        print("-" * 60)
        print(f"Capital total asignado: ${capital_total_asignado:,.0f} de ${capital_maximo:,.0f}")
        print(f"Capital no asignado: ${capital_maximo - capital_total_asignado:,.0f}")
        
        return pesos_optimizados, asignacion_capital
        
    except Exception as e:
        print(f"Error en optimización: {str(e)}")
        return None, None

def analisis_estres(rendimientos, pesos_optimizados, capital_maximo=1000000):
    """Analiza el comportamiento del portafolio en condiciones adversas"""
    print("\n--- ANÁLISIS DE ESTRÉS Y ROBUSTEZ ---")
    
    if rendimientos is None or pesos_optimizados is None:
        print("Error: No hay datos para análisis de estrés")
        return
    
    # Calcular retornos del portafolio
    retornos_portafolio = rendimientos.dot(pesos_optimizados)
    
    # Simular caídas del mercado
    escenarios_caida = [-0.05, -0.10, -0.15, -0.20, -0.30]  # Caídas de 5% a 30%
    
    print("IMPACTO EN CAÍDAS DEL MERCADO:")
    print("-" * 60)
    for caida in escenarios_caida:
        perdida_estimada = capital_maximo * caida
        capital_restante = capital_maximo * (1 + caida)
        print(f"Caída del {abs(caida)*100:2.0f}%: Pérdida ${abs(perdida_estimada):>8,.0f} | "
              f"Capital restante ${capital_restante:>10,.0f}")
    
    # Calcular métricas de riesgo
    var_95 = np.percentile(retornos_portafolio, 5) * capital_maximo
    var_99 = np.percentile(retornos_portafolio, 1) * capital_maximo
    max_drawdown = (retornos_portafolio.cumsum().max() - retornos_portafolio.cumsum()[-1]) * capital_maximo
    
    print("\nMÉTRICAS DE RIESGO:")
    print("-" * 60)
    print(f"Value at Risk (95% confianza)   : Pérdida máxima diaria ${abs(var_95):>8,.0f}")
    print(f"Value at Risk (99% confianza)   : Pérdida máxima diaria ${abs(var_99):>8,.0f}")
    print(f"Drawdown máximo histórico       : ${abs(max_drawdown):>8,.0f}")
    print(f"Volatilidad anual del portafolio: {retornos_portafolio.std() * np.sqrt(252) * 100:.1f}%")

def generar_reporte_final(datos, pronosticos, pesos_optimizados, asignacion_capital):
    """Genera un reporte final consolidado"""
    print("\n" + "="*70)
    print("REPORTE FINAL - RESUMEN EJECUTIVO")
    print("="*70)
    
    # Resumen de activos
    print("\nRESUMEN POR ACTIVO:")
    print("-" * 80)
    print(f"{'ACTIVO':<15} {'PRECIO ACTUAL':<12} {'PRONÓSTICO':<12} {'RETORNO ESP.':<12} {'ASIGNACIÓN':<15} {'PESO':<8}")
    print("-" * 80)
    
    for i, activo in enumerate(datos.columns):
        precio_actual = datos[activo].iloc[-1]
        peso = pesos_optimizados[i] if pesos_optimizados is not None else 0
        asignacion = asignacion_capital[i] if asignacion_capital is not None else 0
        
        if activo in pronosticos:
            pronostico = pronosticos[activo]['precio_pronosticado']
            retorno = pronosticos[activo]['retorno_esperado']
        else:
            pronostico = precio_actual
            retorno = 0
            
        print(f"{activo:<15} ${precio_actual:<11.2f} ${pronostico:<11.2f} {retorno:<11.1f}% ${asignacion:<14,.0f} {peso*100:<7.1f}%")
    
    # Guardar datos en CSV
    try:
        resumen_df = pd.DataFrame({
            'Activo': datos.columns,
            'Precio_Actual': [datos[activo].iloc[-1] for activo in datos.columns],
            'Peso_Optimizado': pesos_optimizados if pesos_optimizados is not None else [0]*len(datos.columns),
            'Asignacion_Capital': asignacion_capital if asignacion_capital is not None else [0]*len(datos.columns)
        })
        
        resumen_df.to_csv('resumen_portafolio.csv', index=False, encoding='utf-8')
        print(f"\n✅ Reporte detallado guardado como: resumen_portafolio.csv")
        
    except Exception as e:
        print(f"No se pudo guardar el reporte CSV: {e}")


def main():
    print("=" * 70)
    print("MODELO ECONOMÉTRICO - OPTIMIZACIÓN DE PORTAFOLIO")
    print("CAPITAL DISPONIBLE: $1,000,000 MXN")
    print("VERSIÓN: Script Robusto (Sin Interfaz Gráfica)")
    print("=" * 70)
    
    try:
        # 1. Obtener tickers del usuario
        tickers = obtener_tickers_usuario()
        
        # 2. Descargar datos
        datos = descargar_datos(tickers, fecha_inicio='2020-01-01')
        
        if datos.empty:
            print("Error: No se pudieron descargar datos. Revisa los tickers.")
            return
        
        print(f"\nDatos descargados exitosamente:")
        print(f"- Período: {datos.index[0].strftime('%Y-%m-%d')} a {datos.index[-1].strftime('%Y-%m-%d')}")
        print(f"- Número de activos: {len(datos.columns)}")
        print(f"- Observaciones por activo: {len(datos)}")
        
        # 3. Análisis de correlaciones
        rendimientos, matriz_correlacion = analizar_correlaciones(datos)
        
        if rendimientos is None:
            print("Error en análisis de correlaciones")
            return
        
        # 4. Pronósticos Monte Carlo
        pronosticos = pronosticar_portafolio(datos)
        
        # 5. Optimización de portafolio
        pesos_optimizados, asignacion_capital = optimizar_portafolio(rendimientos, pronosticos)
        
        # 6. Generar reporte final
        generar_reporte_final(datos, pronosticos, pesos_optimizados, asignacion_capital)
        
        if pesos_optimizados is not None:
            # 7. Análisis de estrés
            analisis_estres(rendimientos, pesos_optimizados)
        
        # 8. Recomendaciones finales
        print("\n" + "=" * 70)
        print("RECOMENDACIONES FINALES:")
        print("=" * 70)
        print("1. Diversifique entre activos de baja correlación")
        print("2. Monitoree regularmente los activos de mayor ponderación")
        print("3. Considere rebalancear trimestralmente")
        print("4. Mantenga un fondo de emergencia fuera del portafolio")
        print("5. Considere instrumentos de cobertura en caso de alta volatilidad")
        print("6. Revise los supuestos del modelo periódicamente")
        print(f"\nGráficos generados:")
        print("   - matriz_correlacion.png")
        print("   - simulaciones_monte_carlo.png")
        print("   - resumen_portafolio.csv")
        
    except Exception as e:
        print(f"Error en ejecución principal: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()