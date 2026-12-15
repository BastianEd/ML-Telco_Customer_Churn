# Prompts EP3 – MLY1101 Machine Learning (Caso A: Telco Customer Churn)

**Cómo usarlos:** pega el **Prompt 0** primero (contexto y reglas). Luego pega los demás **en orden**, uno por mensaje, y revisa el resultado antes de pasar al siguiente. Cada prompt indica qué parte de la rúbrica cubre.

**Rúbrica (lo que más pesa):** IE10 Ensamble 30% · IE12 Selección y justificación del mejor modelo 30% · IE9 Hiperparámetros 20% · IE11 Generalización (validación cruzada) 20%.

---

## Prompt 0 – Contexto y reglas (pegar siempre primero)

```
Actúa como un data scientist semi senior que me ayuda a resolver una evaluación de Machine Learning de DuocUC (MLY1101). Responde siempre en español.

CASO: A – Predicción de abandono de clientes (Telco Customer Churn). Archivo: Telco_Customer_Churn_Dataset.csv. Variable objetivo: Churn (Yes/No).

REQUISITOS DEL PROFESOR:
- Dos modelos supervisados de clasificación, comparados entre sí.
- Una técnica no supervisada para encontrar segmentos de clientes.
- Optimización de hiperparámetros, técnicas de ensamble y validación cruzada.
- Métricas apropiadas para clasificación desbalanceada.
- Análisis de sesgos, limitaciones y ética.
- Metodología CRISP-DM.
- Conclusiones y recomendaciones para el negocio.

ENTREGABLE: UN solo notebook (.ipynb) completamente ejecutable, con código + celdas Markdown. Debe tener introducción (problema, objetivos, KPIs) y conclusión final.

REGLAS DE ESTILO (obligatorias):
- Celdas Markdown: lenguaje claro y semi técnico, bien estructuradas (título, 2–4 frases, y si aplica una lista corta). Sin información redundante ni relleno. No repetir lo que el código ya muestra.
- Evitar palabras raras o poco comunes; usar palabras de uso cotidiano.
- Código limpio, con docstrings y comentarios breves y útiles, nivel semi senior. Preferir funciones eficientes y reutilizables en vez de código repetido.
- Fijar semilla aleatoria (random_state=42) para que sea reproducible.
- Toda interpretación debe apoyarse en un número o gráfico del notebook.
- Gráficos legibles: título, ejes con nombre y una frase que diga qué se concluye.

Responde "Entendido" y espera el siguiente prompt.
```

---

## Prompt 1 – Estructura del notebook, problema, objetivos y KPIs

```
Crea el esqueleto del notebook con esta estructura (celdas Markdown con título y breve descripción, más las celdas de código de imports y configuración):

1. Introducción: problema de negocio, objetivos (general y específicos) y KPIs.
2. Metodología CRISP-DM: tabla breve que relacione cada fase con la sección del notebook.
3. Datos y EDA
4. Preparación de datos
5. Modelos supervisados (línea base)
6. Optimización de hiperparámetros
7. Ensamble
8. Validación cruzada y generalización
9. Aprendizaje no supervisado (segmentación)
10. Comparación y selección del modelo final
11. Sesgos, limitaciones y ética
12. Conclusiones y recomendaciones

Para la sección 1, redacta:
- El problema: una empresa de telecomunicaciones pierde clientes y retenerlos cuesta menos que captar nuevos.
- Objetivo general y 3 objetivos específicos medibles.
- KPIs: 2 técnicos (por ejemplo Recall de la clase Churn y ROC-AUC/PR-AUC) y 2 de negocio (por ejemplo tasa de churn y clientes en riesgo detectados), explicando en una frase por qué cada uno sirve para decidir.

Incluye la celda de imports, configuración de semilla, y carga del CSV con una ruta relativa (data/Telco_Customer_Churn_Dataset.csv).
```

---

## Prompt 2 – EDA (Análisis exploratorio)

```
Escribe la sección 3 (EDA) del notebook. Incluye:

1. Vista general: forma del dataset, tipos de dato, primeras filas.
2. Calidad de datos: nulos, duplicados, valores raros. Revisa en especial TotalCharges (puede venir como texto con espacios vacíos), SeniorCitizen (0/1) y customerID (identificador, no sirve para modelar).
3. Distribución de la variable objetivo Churn y comentario sobre el desbalance.
4. Variables numéricas (tenure, MonthlyCharges, TotalCharges): distribución y comparación entre quienes se van y quienes se quedan.
5. Variables categóricas (contrato, tipo de internet, método de pago, servicios adicionales, etc.): tasa de churn por categoría.
6. Correlaciones entre variables numéricas y con Churn.
7. Cierre: una celda Markdown con los 4–5 hallazgos más importantes (con números), por ejemplo qué tipo de contrato o qué rango de antigüedad concentra más churn.

Usa funciones para no repetir código en los gráficos (por ejemplo una función que grafique la tasa de churn por categoría). Máximo 8–10 gráficos y solo los que aporten.
```

---

## Prompt 3 – Preparación de datos

```
Escribe la sección 4 (Preparación de datos):

1. Limpieza: convertir TotalCharges a numérico y decidir con justificación cómo tratar los casos vacíos (por ejemplo, clientes con tenure=0). Eliminar customerID. Convertir Churn a 0/1.
2. Separar X e y, y dividir en train/test (80/20) con estratificación por Churn.
3. Construir un Pipeline con ColumnTransformer: escalado para numéricas y OneHotEncoder para categóricas. Todo el preprocesamiento debe ajustarse SOLO con train para evitar fuga de datos (data leakage).
4. Explicar en una celda Markdown cómo se manejará el desbalance (por ejemplo class_weight='balanced' o SMOTE dentro del pipeline con imblearn, nunca antes de dividir) y por qué se eligió esa opción.
5. Crear una función reutilizable que reciba un modelo y devuelva el pipeline completo (preprocesamiento + modelo).

Muestra al final la forma de los conjuntos y la proporción de Churn en train y test.
```

---

## Prompt 4 – Modelos supervisados base (comparación inicial)

```
Escribe la sección 5. Entrena y compara, con parámetros por defecto, estos modelos de clasificación:
- Regresión Logística (modelo simple e interpretable)
- Random Forest
- Gradient Boosting (o XGBoost/LightGBM si están disponibles; si no, GradientBoostingClassifier de sklearn)

Crea UNA función que evalúe cualquier modelo y devuelva: Accuracy, Precision, Recall, F1, ROC-AUC y PR-AUC (sobre test), más la matriz de confusión.

Entrega:
1. Tabla comparativa de resultados.
2. Matrices de confusión en una sola figura.
3. Curvas ROC y Precision-Recall de todos los modelos en un mismo gráfico.
4. Celda Markdown breve: explicar por qué Accuracy engaña con clases desbalanceadas y qué métrica priorizamos para este negocio (y por qué).
```

---

## Prompt 5 – Optimización de hiperparámetros (IE9 · 20%)

```
Escribe la sección 6. Optimiza los hiperparámetros de al menos 2 modelos (por ejemplo Regresión Logística y el mejor modelo de árboles).

Requisitos:
- Usar RandomizedSearchCV o GridSearchCV (o Optuna) con validación cruzada estratificada (StratifiedKFold, 5 folds).
- Definir el scoring con justificación (por ejemplo roc_auc o f1/recall, según el KPI elegido).
- Mostrar el espacio de búsqueda en una tabla corta y explicar por qué se eligieron esos rangos.
- Reportar mejores parámetros y comparar "antes vs después" de optimizar en una tabla (mismas métricas de la sección 5).
- Una celda Markdown final que justifique las decisiones y diga con números cuánto mejoró (o si no mejoró, por qué).

El código debe ser eficiente (n_jobs=-1) y no tardar demasiado en ejecutarse; indica el tiempo aproximado.
```

---

## Prompt 6 – Técnicas de ensamble (IE10 · 30%)

```
Escribe la sección 7 sobre ensambles. Implementa y compara:

1. Bagging/Random Forest (ya visto) como referencia.
2. Boosting (Gradient Boosting / XGBoost / LightGBM) con hiperparámetros optimizados.
3. Voting Classifier (soft voting) combinando los mejores modelos optimizados.
4. Stacking Classifier con una Regresión Logística como meta-modelo.

Para cada uno: explicar en 2–3 frases cómo funciona (lenguaje simple) y mostrar métricas en test.

Cierra con:
- Tabla comparativa "modelo individual vs ensamble" y gráfico de barras con ROC-AUC y Recall.
- Celda Markdown que responda con números: ¿el ensamble mejora al mejor modelo individual? ¿Cuánto? ¿Vale la pena la complejidad extra?
```

---

## Prompt 7 – Validación cruzada y generalización (IE11 · 20%)

```
Escribe la sección 8. Evalúa la capacidad de generalización de los modelos finalistas:

1. cross_validate con StratifiedKFold (5 o 10 folds) y varias métricas (ROC-AUC, Recall, F1, Precision). Reportar media y desviación estándar en una tabla.
2. Comparar métricas de train vs validación para detectar sobreajuste (overfitting).
3. Curva de aprendizaje (learning curve) del mejor modelo.
4. Gráfico de cajas (boxplot) con la variación del score entre folds de cada modelo.
5. Celda Markdown: ¿qué modelo es más estable? ¿Hay sobreajuste? Explicar con los números.

Importante: la validación cruzada debe hacerse con el Pipeline completo para que no haya fuga de datos.
```

---

## Prompt 8 – Aprendizaje no supervisado (segmentación)

```
Escribe la sección 9 con una técnica no supervisada para descubrir segmentos de clientes.

1. Usar K-Means sobre los datos preprocesados (sin la variable Churn). Elegir el número de clusters con método del codo y coeficiente de silueta; justificar la elección.
2. Reducir a 2 dimensiones con PCA SOLO para visualizar los clusters.
3. Perfilar cada cluster: promedio de tenure, MonthlyCharges, tipo de contrato más común, servicios principales, y tasa de churn por cluster.
4. Ponerle un nombre simple a cada segmento (por ejemplo "Clientes nuevos con contrato mensual") y proponer una acción de retención distinta para cada uno.
5. Opcional si aporta: usar el cluster como variable extra en el modelo y ver si mejora métricas.

Cierra con una celda Markdown que conecte los segmentos con el riesgo de churn.
```

---

## Prompt 9 – Comparación y selección del modelo final (IE12 · 30%)

```
Escribe la sección 10. Selecciona y justifica el modelo final.

1. Tabla resumen con TODOS los modelos (base, optimizados y ensambles): ROC-AUC, PR-AUC, Recall, Precision, F1, media y desviación en validación cruzada, y tiempo de entrenamiento.
2. Ajuste del umbral de decisión: mostrar cómo cambian Precision y Recall al mover el umbral y elegir uno según el objetivo de negocio (por ejemplo, priorizar Recall porque perder un cliente cuesta más que ofrecerle un descuento a quien no se iba a ir).
3. Evaluación final del modelo elegido en el test set (una sola vez): matriz de confusión y reporte de clasificación.
4. Importancia de variables (feature importance o permutation importance) y, si es posible, SHAP para explicar qué factores empujan el churn.
5. Celda Markdown con la justificación: por qué este modelo, considerando rendimiento, estabilidad, interpretabilidad y aporte al negocio. Traducir el resultado a impacto de negocio (por ejemplo, "de cada 100 clientes que se van, detectamos X").
```

---

## Prompt 10 – Sesgos, limitaciones y ética

```
Escribe la sección 11, breve y concreta:

1. Sesgos posibles: revisar si el modelo rinde distinto por grupos (por ejemplo gender, SeniorCitizen, Partner/Dependents) con una tabla de Recall y Precision por grupo, y comentar con números.
2. Limitaciones de los datos: tamaño, una sola foto en el tiempo (no hay evolución mensual), falta de variables como satisfacción o reclamos, posible desbalance.
3. Limitaciones del modelo: dependencia del umbral, riesgo de que las predicciones cambien con el tiempo (data drift).
4. Consideraciones éticas: privacidad, uso de variables sensibles, riesgo de tratar distinto a clientes por su perfil, y la necesidad de que una persona revise las decisiones importantes.
5. Qué se haría para mitigar cada punto.

Formato: una tabla "Riesgo – Por qué importa – Mitigación" más 2–3 líneas de cierre.
```

---

## Prompt 11 – Conclusiones y recomendaciones

```
Escribe la sección 12 (Conclusiones y recomendaciones), clara y sin repetir lo ya dicho:

1. Resumen de hallazgos principales (máx. 5 puntos con números): qué factores explican el churn, qué segmentos hay, qué modelo ganó y con qué rendimiento.
2. Respuesta a los objetivos específicos de la sección 1 (cumplido / parcialmente, con evidencia).
3. Recomendaciones de negocio: 4–5 acciones concretas, priorizadas, ligadas a los segmentos y a las variables más influyentes (por ejemplo, incentivos para pasar de contrato mensual a anual).
4. Cómo medir el éxito en producción (KPIs y frecuencia de revisión del modelo).
5. Próximos pasos y mejoras futuras (máx. 3).
```

---

## Prompt 12 – Revisión final del notebook

```
Revisa el notebook completo como si fueras el profesor, con la rúbrica en mente (hiperparámetros, ensamble, validación cruzada, selección del modelo). Entrégame:

1. Lista de errores o riesgos: fuga de datos, celdas que no se ejecutan en orden, rutas absolutas, semillas faltantes.
2. Celdas Markdown con información redundante o lenguaje poco claro, y cómo corregirlas.
3. Código repetido que se pueda convertir en función.
4. Verificación de que cada requisito del profesor está cubierto y en qué sección.
5. Estructura final de carpetas sugerida: data/, notebooks/, models/, images/ y README.md.
6. Un README.md corto (en Markdown) con: descripción del problema, cómo ejecutar el notebook, versiones de librerías y resumen de resultados.

Al final, confirma que el notebook corre de principio a fin con "Restart & Run All".
```

---

## Prompt 13 – Guion y diapositivas del video (~10 minutos)

```
Con los resultados del notebook, crea el guion y la estructura de diapositivas para un video de 10 minutos. Debe cubrir TODO lo hecho, con explicaciones fáciles de entender y precisas.

Entrega una tabla con: N° diapositiva · Título · Contenido (máx. 3 ideas cortas) · Gráfico o tabla a mostrar · Tiempo.

Distribución sugerida (ajusta según los resultados):
1. Problema y objetivos (0:45)
2. KPIs y metodología CRISP-DM (0:45)
3. EDA: hallazgos clave (1:30)
4. Preparación de datos (0:45)
5. Modelos base y comparación (1:00)
6. Optimización de hiperparámetros (1:00)
7. Ensambles (1:15)
8. Validación cruzada y generalización (0:45)
9. Segmentación de clientes (1:00)
10. Modelo final y justificación (0:45)
11. Sesgos, limitaciones y ética (0:30)
12. Conclusiones y recomendaciones (1:00)

Luego escribe el guion hablado de cada diapositiva en lenguaje natural y simple (como si hablara una persona, sin leer tecnicismos de más), con los números reales del notebook. Evita repetir información entre diapositivas. Total: ~1.300 palabras para 10 minutos.
```
