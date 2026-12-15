# Predicción de Abandono de Clientes (*Telco Customer Churn*)

**Evaluación Parcial N°3 — MLY1101 Machine Learning | DuocUC**  
**Caso A:** Predicción de fuga de clientes en telecomunicaciones bajo metodología **CRISP-DM**

![Python](https://img.shields.io/badge/Python-3.15.2-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Metodología](https://img.shields.io/badge/Metodolog%C3%ADa-CRISP--DM-2E7D32?style=flat-square)
![Reproducibilidad](https://img.shields.io/badge/random__state-42-5C6BC0?style=flat-square)
![Estado](https://img.shields.io/badge/Notebook-21%2F21%20celdas%20OK-success?style=flat-square)

---

## Ficha del Proyecto e Integrantes

| Campo | Detalle |
| :--- | :--- |
| **Institución / Asignatura** | DuocUC — MLY1101 Machine Learning |
| **Evaluación** | Evaluación Parcial N°3 (EP3) — Informe Técnico Reproducible |
| **Integrantes del grupo** | **Juan Fernandez** · **Cristobal Segovia** · **Bastian Rubio** |
| **Caso desarrollado** | Caso A: Predicción de abandono de clientes (*Telco Customer Churn*) |
| **Modelo final seleccionado** | `VotingClassifier (Soft)` + calibración de umbral (`0.34` OOF) |
| **Rendimiento en Test (`n=1,409`)** | `ROC-AUC = 0.8468` · `PR-AUC = 0.6545` · `Recall = 0.8021` · `F1 = 0.6322` |
| **Notebook ejecutable** | [`notebooks/EP3_MLY1101_Telco_Churn.ipynb`](notebooks/EP3_MLY1101_Telco_Churn.ipynb) |
| **Guion de presentación (10 min)** | [`guion_presentacion.md`](guion_presentacion.md) |

> [!IMPORTANT]
> **Resumen ejecutivo:** El modelo final **`Voting (Soft)`** con umbral calibrado en entrenamiento (`0.34`) alcanza un **`ROC-AUC = 0.8468`** y un **`Recall = 0.8021`** sobre el conjunto de prueba, logrando detectar **300 de los 374 clientes que abandonan la compañía (80 de cada 100 casos reales)**. En paralelo, la segmentación no supervisada (`K-Means, k = 3`) identifica un segmento crítico (**45.1%** de la cartera) con contrato mensual y fibra óptica que concentra una tasa de abandono del **44.04%**.

---

## Tabla de Contenidos

1. [Descripción del Problema de Negocio](#1-descripción-del-problema-de-negocio)
2. [Objetivos del Proyecto y Definición de KPIs](#2-objetivos-del-proyecto-y-definición-de-kpis)
3. [Metodología CRISP-DM y Flujo del Sistema](#3-metodología-crisp-dm-y-flujo-del-sistema)
4. [Fuentes de Datos y Análisis Exploratorio (EDA)](#4-fuentes-de-datos-y-análisis-exploratorio-eda)
5. [Preparación de Datos y Control de Fuga (*Data Leakage*)](#5-preparación-de-datos-y-control-de-fuga-data-leakage)
6. [Modelamiento Supervisado, Optimización, Ensambles y Validación](#6-modelamiento-supervisado-optimización-ensambles-y-validación)
7. [Aprendizaje No Supervisado: Segmentación de Clientes](#7-aprendizaje-no-supervisado-segmentación-de-clientes)
8. [Selección del Modelo Final, Calibración y Explicabilidad](#8-selección-del-modelo-final-calibración-y-explicabilidad)
9. [Sesgos, Limitaciones y Consideraciones Éticas](#9-sesgos-limitaciones-y-consideraciones-éticas)
10. [Conclusiones, Recomendaciones y Monitoreo en Producción](#10-conclusiones-recomendaciones-y-monitoreo-en-producción)
11. [Estructura del Repositorio y Reproducibilidad](#11-estructura-del-repositorio-y-reproducibilidad)

---

## 1. Descripción del Problema de Negocio

Una empresa de telecomunicaciones enfrenta una fuga continua de clientes (*churn*): **1,869 de los 7,043 clientes registrados (26.54%)** terminaron su contrato. En esta industria, adquirir un cliente nuevo mediante campañas comerciales, comisiones e instalación técnica resulta sustancialmente más costoso que retener a un cliente activo.

El desafío consiste en pasar de acciones reactivas o descuentos masivos indiscriminados a un **sistema predictivo basado en datos** capaz de:
1. Anticipar qué clientes presentan mayor probabilidad de abandono antes de que cancelen el servicio.
2. Explicar qué atributos del contrato, facturación o soporte técnico impulsan la fuga.
3. Agrupar la cartera en segmentos homogéneos para diseñar ofertas de retención diferenciadas y rentables.

---

## 2. Objetivos del Proyecto y Definición de KPIs

### 2.1 Objetivos
- **Objetivo general:** Desarrollar y validar una solución reproducible de Machine Learning bajo la metodología CRISP-DM para predecir el abandono de clientes (`Churn`) y descubrir segmentos accionables orientados a la retención comercial.
- **Objetivos específicos:**
  1. **Comprensión y calidad:** Identificar mediante EDA al menos 4 factores con impacto cuantificado sobre el abandono y resolver inconsistencias de formato sin descartar registros válidos.
  2. **Modelado y validación:** Entrenar, optimizar y comparar modelos individuales y de ensamble bajo validación cruzada estratificada, superando `ROC-AUC >= 0.84` y `Recall >= 0.75` para la clase `Churn = Yes`.
  3. **Segmentación y gobernanza:** Descubrir segmentos de clientes mediante aprendizaje no supervisado y auditar el modelo final frente a sesgos demográficos, limitaciones de datos y criterios éticos.

### 2.2 Indicadores Clave de Desempeño (KPIs)

| Categoría | KPI | Meta definida | Resultado logrado | Por qué sirve para tomar decisiones |
| :--- | :--- | :---: | :---: | :--- |
| **Técnico** | **Recall (Sensibilidad clase `Churn=1`)** | $\ge 0.75$ | **0.8021** | Mide la proporción de clientes que realmente se irán y son detectados a tiempo, evitando pérdida de ingresos por falsos negativos. |
| **Técnico** | **ROC-AUC (y PR-AUC)** | $\ge 0.84$ | **0.8468** (`0.6545`) | Evalúa la capacidad global de ordenar correctamente el riesgo de abandono con independencia del punto de corte elegido. |
| **Negocio** | **Clientes en riesgo detectados a tiempo** | $\ge 75\%$ del churn real | **80.2%** (`300 / 374`) | Dimensiona con precisión el universo objetivo de la campaña de retención sin malgastar presupuesto en clientes leales. |
| **Negocio** | **Reducción proyectada de churn** | $-3\text{ a }-5\text{ pp}$ | *A medir en A/B test* | Permite cuantificar en producción el impacto directo de las acciones de retención sobre la base activa y los ingresos recurrentes. |

---

## 3. Metodología CRISP-DM y Flujo del Sistema

El desarrollo sigue estrictamente las seis fases de **CRISP-DM**, asegurando trazabilidad completa desde el requerimiento comercial hasta la serialización del modelo y las recomendaciones de negocio:

```mermaid
flowchart LR
    A["1. Comprensión del Negocio<br/>(Problema, Objetivos, KPIs)"] --> B["2. Comprensión de Datos<br/>(EDA, Calidad, Correlaciones)"]
    B --> C["3. Preparación de Datos<br/>(Limpieza, Split 80/20, Pipeline)"]
    C --> D["4. Modelamiento<br/>(Base, Tuning, Ensambles, K-Means)"]
    D --> E["5. Evaluación<br/>(CV 5-fold, Umbral OOF, SHAP, Sesgos)"]
    E --> F["6. Despliegue y Uso<br/>(.joblib, Plan Comercial, Monitoreo)"]
```

| Fase CRISP-DM | Actividades ejecutadas | Sección en el notebook |
| :--- | :--- | :---: |
| **1. Comprensión del negocio** | Definición del problema de retención, objetivos medibles y KPIs técnicos/negocio. | Sección 1 |
| **2. Comprensión de los datos** | Inspección de estructura, calidad de `TotalCharges`, desbalance y tasas por categoría. | Sección 3 |
| **3. Preparación de los datos** | Limpieza determinística, división estratificada 80/20 y `ColumnTransformer` en `Pipeline`. | Sección 4 |
| **4. Modelamiento** | Modelos base, búsqueda aleatoria de hiperparámetros, Voting/Stacking y `K-Means`. | Secciones 5, 6, 7 y 9 |
| **5. Evaluación** | Validación cruzada (`5 folds`), curva de aprendizaje, ajuste de umbral, SHAP y sesgos. | Secciones 8, 10 y 11 |
| **6. Despliegue (recomendaciones)** | Exportación de `.joblib` + metadatos, hoja de ruta de retención y monitoreo de *drift*. | Secciones 10 y 12 |

---

## 4. Fuentes de Datos y Análisis Exploratorio (EDA)

### 4.1 Descripción del dataset y calidad de datos
- **Fuente:** [`data/Telco_Customer_Churn_Dataset.csv`](data/Telco_Customer_Churn_Dataset.csv) (**7,043 filas × 21 columnas**).
- **Integridad:** **0 filas duplicadas** y **7,043 identificadores únicos** (`customerID`, excluido del modelado por no aportar generalización).
- **Hallazgo de calidad en `TotalCharges`:** Aunque no había valores `NaN` explícitos, la columna venía tipificada como texto con **11 espacios en blanco**. Se comprobó que los 11 casos corresponden exactamente a clientes nuevos con **`tenure = 0`** (y `Churn = No`), por lo que se convirtieron a numérico imputando `0.0` de forma determinística y justificada.
- **Variable `SeniorCitizen`:** Codificada originalmente como entero `0/1` (`5,901` no-senior / `1,142` senior); se estandarizó a `'No'` / `'Yes'` para consistencia en análisis y codificación categórica.
- **Desbalance de la variable objetivo (`Churn`):** **5,174 clientes `No` (73.46%)** frente a **1,869 clientes `Yes` (26.54%)**, una razón aproximada de `2.77 : 1`.

<p align="center">
  <img src="images/eda_target_churn.png" alt="Distribución de Churn" width="82%"/>
</p>

### 4.2 Comportamiento de variables numéricas y categóricas

| Variable numérica | Media (`No Churn` vs `Churn`) | Mediana (`No Churn` vs `Churn`) | Desv. Est. (`No` vs `Yes`) | Interpretación |
| :--- | :---: | :---: | :---: | :--- |
| **`tenure` (meses)** | `37.57` vs **`17.98`** | `38.0` vs **`10.0`** | `24.11` vs `19.53` | La fuga se concentra en los primeros meses (`r = -0.35` con `Churn`). |
| **`MonthlyCharges` (\$)** | `61.27` vs **`74.44`** | `64.43` vs **`79.65`** | `31.09` vs `24.67` | Planes mensuales más costosos presentan mayor propensión al abandono. |
| **`TotalCharges` (\$)** | `2,549.91` vs **`1,531.80`** | `1,679.52` vs **`703.55`** | `2,329.95` vs `1,890.82` | Refleja la menor permanencia acumulada de quienes cancelan temprano. |

| Factor categórico | Categoría crítica (`n`) | Tasa de Churn | Categoría de contraste (`n`) | Tasa de Churn |
| :--- | :--- | :---: | :--- | :---: |
| **Tipo de contrato (`Contract`)** | `Month-to-month` (`3,875`) | **42.71%** | `Two year` (`1,695`) / `One year` (`1,473`) | **2.83%** / **11.27%** |
| **Servicio de internet (`InternetService`)** | `Fiber optic` (`3,096`) | **41.89%** | `DSL` (`2,421`) / `No` (`1,526`) | **18.96%** / **7.40%** |
| **Método de pago (`PaymentMethod`)** | `Electronic check` (`2,365`) | **45.29%** | `Credit card (auto)` (`1,522`) / `Bank transfer` (`1,544`) | **15.24%** / **16.71%** |
| **Seguridad en línea (`OnlineSecurity`)** | `No` (`3,498`) | **41.77%** | `Yes` (`2,019`) | **14.61%** |
| **Soporte técnico (`TechSupport`)** | `No` (`3,473`) | **41.64%** | `Yes` (`2,044`) | **15.17%** |
| **Facturación electrónica (`PaperlessBilling`)** | `Yes` (`4,171`) | **33.57%** | `No` (`2,872`) | **16.33%** |

<p align="center">
  <img src="images/eda_numeric_by_churn.png" alt="Variables numéricas por Churn" width="90%"/>
</p>
<p align="center">
  <img src="images/eda_cat_contract_billing.png" alt="Tasa de Churn por contrato, internet y pago" width="88%"/>
</p>

---

## 5. Preparación de Datos y Control de Fuga (*Data Leakage*)

Para garantizar que ninguna estadística del conjunto de prueba contamine el entrenamiento o la validación cruzada:
1. **Limpieza determinística (`clean_telco_data`):** conversión de `TotalCharges` (`0.0` cuando `tenure = 0`), eliminación de `customerID`, mapeo de `SeniorCitizen` (`0/1` $\rightarrow$ `'No'/'Yes'`) y binarización de `Churn` (`'No'/'Yes'` $\rightarrow$ `0/1`).
2. **División estratificada `80 / 20` (`random_state=42`):**
   - **Entrenamiento (`X_train`):** `5,634` clientes (`1,495` positivos = `26.54%`).
   - **Prueba (`X_test`):** `1,409` clientes (`374` positivos = `26.54%`).
3. **Encapsulamiento en `Pipeline`:** Todo preprocesamiento (`StandardScaler` sobre las 3 variables numéricas y `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` sobre las 16 variables categóricas) se ejecuta mediante `ColumnTransformer` dentro del `Pipeline`, ajustándose **exclusivamente** sobre cada partición de entrenamiento.
4. **Estrategia frente al desbalance:** Se prefirió `class_weight='balanced'` / `'balanced_subsample'` (en los algoritmos compatibles) y **ajuste posterior del umbral de decisión** mediante predicciones *out-of-fold* en lugar de sobremuestreo SMOTE, evitando generar perfiles sintéticos poco realistas sobre 46 columnas binarias codificadas.

---

## 6. Modelamiento Supervisado, Optimización, Ensambles y Validación

### 6.1 Modelos línea base (parámetros por defecto)
Los modelos base alcanzan entre **78.35% y 80.55% de Accuracy**, pero este indicador resulta engañoso ante una clase mayoritaria del **73.5%**: todos los modelos base dejan escapar casi la mitad de los clientes en riesgo (`Recall` entre **0.5053** y **0.5588**).

<p align="center">
  <img src="images/baseline_roc_pr_curves.png" alt="Curvas ROC y Precision-Recall línea base" width="88%"/>
</p>

### 6.2 Optimización de hiperparámetros (IE9 · 20%)
Se utilizó `RandomizedSearchCV` con `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` optimizando **`ROC-AUC`** (tiempo total de búsqueda: **54.04 s** con `n_jobs=-1`).

| Modelo | Mejores hiperparámetros encontrados | CV ROC-AUC | Cambio Test `ROC-AUC` | Cambio Test `Recall` |
| :--- | :--- | :---: | :---: | :---: |
| **LR Optimizada** | `C = 5.0`, `class_weight = None` | `0.8464` | `0.8420` $\rightarrow$ `0.8415` (`-0.0005`) | `0.5588` $\rightarrow$ `0.5588` (`0.0000`) |
| **RF Optimizado** | `n_estimators = 350`, `max_depth = 7`, `min_samples_leaf = 6`, `max_features = 0.4`, `class_weight = 'balanced_subsample'` | `0.8480` | `0.8183` $\rightarrow$ **`0.8441`** (`+0.0258`) | `0.5053` $\rightarrow$ **`0.7807`** (`+27.5 pp`) |
| **GB Optimizado** | `n_estimators = 150`, `learning_rate = 0.03`, `max_depth = 3`, `min_samples_leaf = 5`, `subsample = 0.7` | **`0.8507`** | `0.8433` $\rightarrow$ **`0.8469`** (`+0.0036`) | `0.5160` $\rightarrow$ `0.5107` (`-0.5 pp`) |

> [!NOTE]
> En Regresión Logística, optimizar `ROC-AUC` mantuvo `class_weight=None` porque los pesos no alteran el ordenamiento lineal de las probabilidades; en contraste, regularizar profundidad y hojas en Random Forest eliminó el sobreajuste inicial y elevó sustancialmente tanto `ROC-AUC` como `Recall`.

### 6.3 Técnicas de ensamble (IE10 · 30%)
Se compararon cuatro estrategias de ensamble combinando los tres estimadores optimizados: **Bagging** (`RF Optimizado`), **Boosting** (`GB Optimizado`), **`VotingClassifier (soft)`** y **`StackingClassifier`** (con `LogisticRegression(class_weight='balanced')` como meta-modelo y `cv=5`).

- En discriminación global (`ROC-AUC`), **`GB Optimizado` (`0.8469`)**, **`Voting (Soft)` (`0.8468`)** y **`Stacking` (`0.8459`)** muestran un desempeño muy parejo en test.
- Sin modificar el umbral estándar (`0.50`), **`Stacking (Meta-LR)`** eleva el `Recall` a **`0.7754`** (`F1 = 0.6277`), y **`Voting (Soft)`** mejora el `Recall` respecto a `GB` (`0.6203` vs `0.5107`) logrando la mejor calibración global para el posterior ajuste de umbral.

<p align="center">
  <img src="images/ensemble_comparison.png" alt="Comparación modelos individuales vs ensambles" width="84%"/>
</p>

### 6.4 Validación cruzada y generalización (IE11 · 20%)
Evaluación del **`Pipeline` completo** en `5 folds` estratificados sobre `X_train` (`5,634` clientes), comparando *train* vs *validación* para verificar estabilidad y sobreajuste:

| Modelo | Train ROC-AUC | Val ROC-AUC (media ± std) | Gap ROC-AUC | Val Recall (media ± std) | Val F1 (media ± std) | Val Precision (media ± std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Voting (Soft)`** | `0.8801` | **`0.8513 ± 0.0109`** | `0.0288` | `0.6214 ± 0.0373` | `0.6252 ± 0.0320` | `0.6296 ± 0.0322` |
| `GB Optimizado` | `0.8706` | `0.8507 ± 0.0114` | `0.0199` | `0.5144 ± 0.0221` | `0.5843 ± 0.0227` | `0.6766 ± 0.0277` |
| `Stacking (Meta-LR)` | `0.8862` | `0.8504 ± 0.0103` | `0.0358` | **`0.7719 ± 0.0273`** | **`0.6375 ± 0.0168`** | `0.5433 ± 0.0160` |
| `RF Optimizado` | `0.8989` | `0.8480 ± 0.0097` | `0.0510` | `0.7652 ± 0.0302` | `0.6307 ± 0.0159` | `0.5367 ± 0.0122` |
| `LR Optimizada` | `0.8499` | `0.8464 ± 0.0128` | **`0.0035`** | `0.5492 ± 0.0404` | `0.5968 ± 0.0306` | `0.6548 ± 0.0274` |

<p align="center">
  <img src="images/cv_boxplots.png" alt="Boxplots de validación cruzada" width="88%"/>
</p>
<p align="center">
  <img src="images/learning_curve.png" alt="Curva de aprendizaje Voting Soft" width="68%"/>
</p>

---

## 7. Aprendizaje No Supervisado: Segmentación de Clientes

Se aplicó **`K-Means`** sobre las variables preprocesadas (sin `Churn`) ajustado sobre `X_train`. Evaluando el rango `k = 2..8`, se eligió **`k = 3`** porque presenta el mayor codo en la inercia (`51,022.3` en `k=2` $\rightarrow$ `40,529.1` en `k=3`, caída de `20.6%`, frente a `37,552.6` en `k=4`) manteniendo un coeficiente de silueta de **`0.2489`** (prácticamente igual al máximo de `k=2`: `0.2506`). La proyección **PCA 2D** (`47.4%` de varianza explicada) confirma la separación clara de los tres grupos:

| Cluster | Nombre del segmento | Clientes (%) | `tenure` medio | Cargo mensual medio | Contrato / Internet predominante | Tasa de Churn | Acción recomendada |
| :---: | :--- | :---: | :---: | :---: | :--- | :---: | :--- |
| **0** | **Básicos sin internet** | `1,526` (`21.67%`) | `30.55` meses | `\$21.08` | `Two year` / Sin internet | **7.40%** | *Upselling* gradual a planes de internet básico con permanencia. |
| **1** | **Riesgo crítico mensual** | `3,177` (`45.11%`) | `15.24` meses | `\$67.78` | `Month-to-month` / `Fiber optic` | **44.04%** | Oferta de migración a contrato anual en meses 3–6 + *pack* de soporte/seguridad. |
| **2** | **Consolidados alto valor** | `2,340` (`33.22%`) | `56.82` meses | `\$89.15` | `Two year` / `Fiber optic` | **15.26%** | Programa de fidelización VIP y beneficios por renovación anticipada. |

> Se probó además incorporar el cluster como variable adicional dentro de un `Pipeline` supervisado sin fuga (`GB + Cluster KMeans`): el `ROC-AUC` pasó de `0.8469` a `0.8474` (`+0.0005`), demostrando que los árboles supervisados ya capturan esa información, mientras que la segmentación conserva su valor estratégico para diseñar campañas comerciales.

<p align="center">
  <img src="images/kmeans_pca_profile.png" alt="Clusters en PCA 2D y tasa de Churn por segmento" width="88%"/>
</p>

---

## 8. Selección del Modelo Final, Calibración y Explicabilidad

### 8.1 Tabla comparativa consolidada (todos los modelos en Test)

| Modelo | ROC-AUC | PR-AUC | Recall | Precision | F1 | Accuracy | Tiempo (s) | CV ROC-AUC (5-fold) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Voting (Soft)` [umbral `0.34` — Final]** | **0.8468** | **0.6545** | **0.8021** | **0.5217** | **0.6322** | **0.7523** | `1.38` | **`0.8513 ± 0.0109`** |
| `GB Optimizado` | 0.8469 | 0.6634 | 0.5107 | 0.6655 | 0.5779 | 0.8020 | `19.90` | `0.8507 ± 0.0114` |
| `Voting (Soft)` [umbral `0.50`] | 0.8468 | 0.6545 | 0.6203 | 0.6073 | 0.6138 | 0.7928 | `1.38` | `0.8513 ± 0.0109` |
| `Stacking (Meta-LR)` | 0.8459 | 0.6523 | 0.7754 | 0.5273 | 0.6277 | 0.7559 | `7.69` | `0.8504 ± 0.0103` |
| `RF Optimizado` | 0.8441 | 0.6567 | 0.7807 | 0.5358 | 0.6355 | 0.7622 | `24.49` | `0.8480 ± 0.0097` |
| `GB Base` | 0.8433 | 0.6600 | 0.5160 | 0.6655 | 0.5813 | 0.8027 | `0.98` | N/A (línea base) |
| `LR Base` | 0.8420 | 0.6337 | 0.5588 | 0.6572 | 0.6040 | 0.8055 | `0.07` | N/A (línea base) |
| `LR Optimizada` | 0.8415 | 0.6293 | 0.5588 | 0.6572 | 0.6040 | 0.8055 | `9.47` | `0.8464 ± 0.0128` |
| `RF Base` | 0.8183 | 0.5997 | 0.5053 | 0.6117 | 0.5534 | 0.7835 | `0.30` | N/A (línea base) |

### 8.2 Justificación de la selección y calibración del umbral (IE12 · 30%)
Se selecciona **`Voting (Soft)`** porque lidera la validación cruzada (`0.8513 ± 0.0109`), mantiene una brecha de sobreajuste baja (`0.0288`), entrena en `1.38 s` y combina las fortalezas de Regresión Logística, Random Forest y Gradient Boosting.

Utilizando únicamente probabilidades *out-of-fold* sobre `X_train` (`cross_val_predict`), se fijó el umbral en **`0.34`** (obteniendo en CV OOF `Recall = 0.7946`, `Precision = 0.5289`, `F1 = 0.6351`). Al evaluarlo **una sola vez sobre `X_test` (`1,409` clientes)**:
- **Verdaderos Positivos (`TP`):** `300` clientes en riesgo detectados correctamente (**80.2% de los `374` abandonos reales**).
- **Falsos Negativos (`FN`):** `74` clientes que se van sin alerta.
- **Verdaderos Negativos (`TN`):** `760` clientes leales clasificados correctamente.
- **Falsos Positivos (`FP`):** `275` clientes leales contactados preventivamente (costo acotado frente a perder un cliente).

<p align="center">
  <img src="images/threshold_tuning.png" alt="Calibración de umbral en CV OOF" width="52%"/>
  <img src="images/final_confusion_matrix.png" alt="Matriz de confusión final en test" width="42%"/>
</p>

### 8.3 Explicabilidad (*Permutation Importance* y SHAP)
Tanto la importancia por permutación sobre el `Pipeline` completo como los valores **SHAP** del componente *Gradient Boosting* coinciden en los impulsores principales del abandono:

| Ranking | Variable (`Permutation Importance`) | Caída promedio `ROC-AUC` (± std) | Dirección del efecto observada en SHAP |
| :---: | :--- | :---: | :--- |
| **1** | `tenure` | `0.0698 ± 0.0026` | Menor antigüedad empuja fuertemente hacia `Churn = 1`. |
| **2** | `Contract` | `0.0648 ± 0.0053` | `Contract_Month-to-month` eleva el riesgo; `Two year` lo reduce. |
| **3** | `InternetService` | `0.0340 ± 0.0071` | `Fiber optic` aumenta la probabilidad de abandono. |
| **4** | `MonthlyCharges` | `0.0139 ± 0.0038` | Cargos mensuales altos incrementan el riesgo. |
| **5** | `OnlineSecurity` | `0.0058 ± 0.0017` | No tener seguridad en línea (`No`) eleva el churn. |
| **6** | `TechSupport` | `0.0033 ± 0.0013` | No contar con soporte técnico (`No`) empuja hacia el abandono. |
| **7** | `TotalCharges` | `0.0032 ± 0.0010` | Montos acumulados muy bajos refuerzan la alerta temprana. |

<p align="center">
  <img src="images/shap_summary.png" alt="Resumen SHAP de variables" width="76%"/>
</p>

---

## 9. Sesgos, Limitaciones y Consideraciones Éticas

### 9.1 Auditoría de desempeño por subgrupos en `X_test`

| Variable | Grupo | `N_test` | Tasa Churn Real | Tasa Pred. Positiva | Recall | Precision | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `gender` | `Female` / `Male` | `687` / `722` | `0.2809` / `0.2507` | `0.4032` / `0.4127` | `0.7824` / `0.8232` | `0.5451` / `0.5000` | `0.6426` / `0.6221` |
| `SeniorCitizen` | `No` / `Yes` | `1,187` / `222` | `0.2325` / **`0.4414`** | `0.3606` / **`0.6622`** | `0.7645` / **`0.9082`** | `0.4930` / `0.6054` | `0.5994` / `0.7265` |
| `Partner` | `No` / `Yes` | `736` / `673` | `0.3370` / `0.1872` | `0.5326` / `0.2719` | `0.8589` / `0.6905` | `0.5434` / `0.4754` | `0.6656` / `0.5631` |
| `Dependents` | `No` / `Yes` | `978` / `431` | `0.3098` / `0.1647` | `0.4959` / `0.2088` | `0.8416` / `0.6338` | `0.5258` / `0.5000` | `0.6472` / `0.5590` |

### 9.2 Matriz de riesgos y mitigación

| Riesgo / Limitación | Por qué importa | Mitigación propuesta |
| :--- | :--- | :--- |
| **Disparidad entre subgrupos demográficos** | En adultos mayores (`SeniorCitizen=Yes`) el modelo alerta al `66.2%` (`Recall = 0.9082`) y en clientes sin red familiar supera el `84%` de sensibilidad; cualquier uso punitivo sería discriminatorio. | Restringir las salidas del modelo exclusivamente a **beneficios o mejoras de servicio** (nunca alzas de tarifa ni restricciones) y auditar métricas trimestralmente. |
| **Datos estáticos (sin historial temporal)** | El dataset refleja un corte único de `7,043` clientes sin reclamos en *call center*, interrupciones de red ni encuestas NPS. | Incorporar variables dinámicas de tickets técnicos, reclamos y caídas de tráfico antes del despliegue productivo. |
| **Dependencia del umbral y *data drift*** | Cambios de precios, competencia o nuevas promociones desplazan las probabilidades y degradan la calibración del umbral `0.34`. | Monitorear mensualmente la estabilidad poblacional (*PSI/drift*) y recalibrar umbral o reentrenar cada 3–6 meses. |
| **Privacidad y variables sensibles** | Incluir atributos demográficos como `gender` o edad puede inducir sesgos indirectos ante decisiones automatizadas. | Evaluar retirar `gender` en producción (su aporte predictivo es marginal) y mantener **revisión humana** sobre campañas de alto incentivo. |

---

## 10. Conclusiones, Recomendaciones y Monitoreo en Producción

### 10.1 Cumplimiento de objetivos
- **Objetivo 1 (EDA y calidad):** Cumplido. Se cuantificaron los factores dominantes (`Month-to-month` `42.71%`, `Electronic check` `45.29%`, `Fiber optic` `41.89%`, `tenure` mediana `10` meses) y se recuperaron los `11` registros de `TotalCharges` sin pérdida de datos.
- **Objetivo 2 (Modelado y KPIs):** Cumplido. `Voting (Soft)` con umbral `0.34` logró **`ROC-AUC = 0.8468`** (meta $\ge 0.84$) y **`Recall = 0.8021`** (meta $\ge 0.75$) en test, con baja varianza en CV (`0.8513 ± 0.0109`).
- **Objetivo 3 (Segmentación y ética):** Cumplido. Se definieron 3 perfiles accionables (`K-Means`) y se documentó la auditoría de sesgos y mitigaciones éticas.

### 10.2 Recomendaciones de negocio priorizadas
1. **Migración incentivada a contratos anuales (Prioridad 1 — Cluster 1):** Ofrecer un descuento escalonado o mes bonificado entre los meses 3 y 6 a clientes `Month-to-month` con probabilidad de fuga sobre `0.34`.
2. **Paquete preventivo de soporte y seguridad en fibra óptica (Prioridad 2):** Incluir `TechSupport` y `OnlineSecurity` sin costo adicional los primeros 3 meses en altas de `Fiber optic` para reducir fricción temprana (`41.7%` churn sin estos servicios).
3. **Incentivo de migración a pago automático (Prioridad 3):** Bonificación única en boleta para migrar usuarios de `Electronic check` (`45.29%` churn) hacia tarjeta o transferencia automática (`~15–17%` churn).
4. **Onboarding reforzado en los primeros 90 días (Prioridad 4):** Seguimiento proactivo de calidad de servicio en clientes nuevos (`tenure <= 6`) del segmento crítico.

### 10.3 Medición en producción y próximos pasos
- **Evaluación en operación:** Implementar pruebas **A/B controladas** midiendo mensualmente la tasa real de retención en grupo intervenido vs control, el ROI neto de los incentivos y el *drift* de variables; activar reentrenamiento trimestral si `ROC-AUC` cae bajo `0.80`.
- **Próximos pasos:** (1) Integrar historial de reclamos y tickets de soporte; (2) Evaluar librerías de *gradient boosting* especializadas (`XGBoost`/`LightGBM`) al escalar volumen de datos; (3) Desplegar *scoring* semanal por lotes conectado al CRM comercial.

---

## 11. Estructura del Repositorio y Reproducibilidad

```text
Telco_Dataset/
├── data/
│   └── Telco_Customer_Churn_Dataset.csv      # Dataset original (7,043 x 21)
├── notebooks/
│   └── EP3_MLY1101_Telco_Churn.ipynb         # Notebook completo y ejecutable (12 secciones)
├── models/
│   ├── final_churn_model.joblib              # Pipeline Voting (Soft) entrenado
│   └── model_metadata.json                   # Umbral (0.34), semilla y métricas en test
├── images/                                   # 16 gráficos generados automáticamente
├── guion_presentacion.md                     # Diapositivas y guion hablado (~10 min)
└── README.md                                 # Informe técnico del proyecto
```

### Entorno verificado y ejecución paso a paso
- **Versiones probadas:** `Python 3.15.2`, `pandas 3.1.1`, `numpy 2.5.4`, `scikit-learn 1.9.1`, `matplotlib 3.11.2`, `seaborn 0.13.2`, `shap 0.54.1`, `joblib 1.6.0`.
- **Cómo reproducir el notebook completo:**
  1. Abrir [`notebooks/EP3_MLY1101_Telco_Churn.ipynb`](notebooks/EP3_MLY1101_Telco_Churn.ipynb) en JupyterLab o VS Code.
  2. Seleccionar **"Restart & Run All"**. El notebook resuelve todas las rutas de manera relativa (`data/`, `images/`, `models/`) y fija `RANDOM_STATE = 42`.
- **Cómo usar el modelo serializado para inferencia:**
  ```python
  import json, joblib, pandas as pd

  modelo = joblib.load("models/final_churn_model.joblib")
  meta = json.loads(open("models/model_metadata.json", encoding="utf-8").read())

  prob_churn = modelo.predict_proba(X_nuevos)[:, 1]
  alerta_churn = (prob_churn >= meta["chosen_threshold"]).astype(int)
  ```
