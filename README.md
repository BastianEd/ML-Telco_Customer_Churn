# Predicción de Abandono de Clientes — Telco Customer Churn (MLY1101 · EP3)

Solución reproducible de Machine Learning (Caso A) desarrollada bajo la metodología **CRISP-DM** para predecir el abandono de clientes (`Churn`) y descubrir segmentos accionables de retención.

---

## 1. Descripción del problema de negocio
Una empresa de telecomunicaciones enfrenta una pérdida continua de clientes (**26.5%** de tasa de abandono en su base histórica). Dado que adquirir un cliente nuevo es significativamente más costoso que retener a uno actual, el negocio necesita anticipar qué clientes tienen mayor riesgo de irse y qué factores explican ese abandono para ejecutar campañas de retención focalizadas.

## 2. Objetivos del proyecto
- **Objetivo general:** Desarrollar y validar un flujo reproducible de Machine Learning bajo CRISP-DM que prediga `Churn` e identifique segmentos de clientes para apoyar decisiones comerciales de retención.
- **Objetivos específicos:**
  1. Identificar mediante EDA al menos 4 factores con mayor impacto numérico en `Churn` y limpiar los datos sin pérdida injustificada de registros.
  2. Entrenar, optimizar y comparar modelos supervisados individuales y de ensamble bajo validación cruzada estratificada, superando `ROC-AUC >= 0.84` y `Recall >= 0.75`.
  3. Descubrir segmentos de clientes con aprendizaje no supervisado y auditar sesgos, limitaciones y aspectos éticos del modelo final.

## 3. Definición de KPIs
| Tipo | KPI | Meta | Utilidad para la decisión |
| :--- | :--- | :---: | :--- |
| **Técnico** | `Recall` (clase `Churn = 1`) | $\ge 0.75$ | Mide cuántos clientes que realmente se irán detectamos a tiempo, reduciendo pérdidas de ingresos por falsos negativos. |
| **Técnico** | `ROC-AUC` (y `PR-AUC`) | $\ge 0.84$ | Evalúa la capacidad de ordenar correctamente el riesgo de abandono con independencia del umbral de corte. |
| **Negocio** | Clientes en riesgo detectados | $\ge 75\%$ del churn real | Dimensiona con precisión el público objetivo de las campañas de retención. |
| **Negocio** | Reducción de tasa de churn | $-3\text{ a }-5\text{ pp}$ | Mide el impacto comercial directo de las acciones de retención sobre la base activa. |

## 4. Descripción de las fuentes de datos
- **Archivo:** [`data/Telco_Customer_Churn_Dataset.csv`](data/Telco_Customer_Churn_Dataset.csv)
- **Tamaño:** 7,043 filas y 21 columnas (`customerID`, 16 atributos categóricos/demográficos y de servicios, 3 numéricos: `tenure`, `MonthlyCharges`, `TotalCharges`, y la variable objetivo `Churn`).
- **Calidad:** 0 filas duplicadas y 0 valores `NaN` explícitos; se detectaron **11 espacios en blanco** en `TotalCharges` correspondientes exactamente a clientes con `tenure = 0` (sin cobro acumulado aún) y se observó un desbalance moderado (**73.5%** `No` vs **26.5%** `Yes`).

## 5. Metodología utilizada (CRISP-DM)
| Fase CRISP-DM | Implementación en el proyecto | Sección del notebook |
| :--- | :--- | :---: |
| Comprensión del negocio | Problema de retención, objetivos y KPIs técnicos/negocio | Sección 1 |
| Comprensión de los datos | EDA, calidad de datos, tasas por categoría y correlaciones | Sección 3 |
| Preparación de los datos | Limpieza, split estratificado 80/20 y `Pipeline` sin fuga | Sección 4 |
| Modelamiento | Modelos base, búsqueda de hiperparámetros, ensambles y K-Means | Secciones 5, 6, 7 y 9 |
| Evaluación | Validación cruzada (5 folds), umbral OOF, SHAP y auditoría de sesgos | Secciones 8, 10 y 11 |
| Despliegue | Guardado en `models/`, monitoreo propuesto y plan comercial | Secciones 10 y 12 |

## 6. Preparación y Análisis Exploratorio (EDA)
- **Limpieza:** Conversión de `TotalCharges` a numérico imputando los 11 casos con `tenure = 0` a `0.0`, eliminación de `customerID`, estandarización de `SeniorCitizen` (`No`/`Yes`) y binarización de `Churn` (`0`/`1`).
- **Prevención de fuga de datos:** División estratificada `80/20` (`5,634` train / `1,409` test) y encapsulamiento de `StandardScaler` + `OneHotEncoder(handle_unknown='ignore')` dentro de `Pipeline` ajustado únicamente sobre entrenamiento.
- **Hallazgos clave del EDA:**
  - Contrato `Month-to-month`: **42.7%** de churn (vs **11.3%** a 1 año y **2.8%** a 2 años).
  - Antigüedad (`tenure`): mediana de **10 meses** en quienes se van vs **38 meses** en quienes permanecen (`r = -0.35`).
  - Fibra óptica (`41.9%`), cheque electrónico (`45.3%`) y ausencia de soporte técnico (`41.6%`) o seguridad (`41.8%`) duplican el promedio de abandono.

## 7. Desarrollo, optimización y ensamble de modelos
Se evaluaron tres familias base (`LogisticRegression`, `RandomForestClassifier`, `GradientBoostingClassifier`), luego optimizadas con `RandomizedSearchCV` (`StratifiedKFold = 5`, `scoring='roc_auc'`), y combinadas mediante `VotingClassifier (soft)` y `StackingClassifier (meta-LR balanceado)`:

| Modelo | ROC-AUC (Test) | PR-AUC (Test) | Recall (Test) | F1 (Test) | CV ROC-AUC (5-fold) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Voting (Soft) [umbral 0.34 — Final]** | **0.8468** | **0.6545** | **0.8021** | **0.6322** | **0.8513 ± 0.0109** |
| Voting (Soft) [umbral 0.50] | 0.8468 | 0.6545 | 0.6203 | 0.6138 | 0.8513 ± 0.0109 |
| GB Optimizado | 0.8469 | 0.6634 | 0.5107 | 0.5779 | 0.8507 ± 0.0114 |
| Stacking (Meta-LR balanceado) | 0.8459 | 0.6523 | 0.7754 | 0.6277 | 0.8504 ± 0.0103 |
| RF Optimizado | 0.8441 | 0.6567 | 0.7807 | 0.6355 | 0.8480 ± 0.0097 |
| LR Optimizada | 0.8415 | 0.6293 | 0.5588 | 0.6040 | 0.8464 ± 0.0128 |
| GB Base | 0.8433 | 0.6600 | 0.5160 | 0.5813 | N/A |
| LR Base | 0.8420 | 0.6337 | 0.5588 | 0.6040 | N/A |
| RF Base | 0.8183 | 0.5997 | 0.5053 | 0.5534 | N/A |

- **Segmentación no supervisada (`K-Means`, `k = 3`):**
  - **Cluster 0 (21.7%):** Clientes básicos sin internet (`tenure` 30.6 meses, cargo \$21.08) — **7.40% churn**.
  - **Cluster 1 (45.1%):** Clientes recientes con contrato mensual y fibra óptica (`tenure` 15.2 meses, cargo \$67.78) — **44.04% churn**.
  - **Cluster 2 (33.2%):** Clientes consolidados de alto valor (`tenure` 56.8 meses, cargo \$89.15) — **15.26% churn**.

## 8. Evaluación final, sesgos y explicabilidad
- **Modelo elegido:** `Voting (Soft)` con umbral **`0.34`** calibrado sobre predicciones *out-of-fold* de entrenamiento. En `X_test` (`1,409` clientes) detecta **300 de los 374 clientes que abandonan (80.2% de Recall)**, equivalente a **80 de cada 100 churners reales**, con `Precision = 0.5217` y `ROC-AUC = 0.8468`.
- **Explicabilidad (SHAP y Permutation Importance):** Confirman como factores determinantes `Contract_Month-to-month`, `tenure`, `OnlineSecurity_No`, `InternetService_Fiber optic`, `MonthlyCharges`, `TechSupport_No` y `PaymentMethod_Electronic check`.
- **Sesgos y ética:** La auditoría por subgrupos mostró mayor tasa de alertas en `SeniorCitizen = Yes` (`Recall = 0.9082`, tasa real `44.1%`) y clientes sin `Partner`/`Dependents`. El modelo debe emplearse exclusivamente para ofrecer **beneficios de retención con revisión humana**, monitoreando *data drift* trimestralmente.

## 9. Conclusiones y recomendaciones
1. **Migrar contratos mensuales a anuales** mediante incentivos en los meses 3–6 para clientes del Cluster 1.
2. **Incluir soporte técnico y seguridad en línea** promocional en planes de fibra óptica durante los primeros meses.
3. **Incentivar pagos automáticos** frente al cheque electrónico (`45.3%` de churn).
4. **Reforzar el *onboarding* en los primeros 90 días** y evaluar el impacto en producción con pruebas A/B y monitoreo trimestral.

---

## Estructura del proyecto y cómo ejecutarlo

```text
Telco_Dataset/
├── data/
│   └── Telco_Customer_Churn_Dataset.csv
├── notebooks/
│   └── EP3_MLY1101_Telco_Churn.ipynb
├── models/
│   ├── final_churn_model.joblib
│   └── model_metadata.json
├── images/                  # Gráficos exportados desde el notebook
├── guion_presentacion.md    # Estructura de diapositivas y guion (~10 min)
└── README.md
```

### Cómo reproducir el notebook
1. Clonar o abrir la carpeta raíz del proyecto.
2. Verificar las dependencias instaladas (probado con **Python 3.15.2**, `pandas 3.1.1`, `numpy 2.5.4`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `shap 0.54.1`, `joblib 1.6.0`).
3. Abrir [`notebooks/EP3_MLY1101_Telco_Churn.ipynb`](notebooks/EP3_MLY1101_Telco_Churn.ipynb) en Jupyter o VS Code y ejecutar **"Restart & Run All"**. Todos los caminos son relativos (`../data/...` o `data/...`) y la semilla es fija (`random_state=42`).
