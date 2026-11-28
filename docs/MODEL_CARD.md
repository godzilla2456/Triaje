# Ficha del modelo (Model Card) — Triaje · Urgencias

## Resumen
Sistema que estima la probabilidad de cada nivel KTAS (1–5) al ingreso a urgencias a partir de un **Random Forest** (300 árboles,
`class_weight="balanced"`, semilla 42) y una red neuronal, tolera **signos vitales faltantes**, decide por **costo esperado** con costos asimétricos y
entrega un **rango de niveles plausibles**. Se usa junto con reglas clínicas de alerta. XGBoost se evaluó como referencia (rendimiento equivalente).

## Uso previsto
- **Sí:** apoyo a la decisión del personal de triaje; priorización y reevaluación de pacientes en espera; práctica docente.
- **No:** reemplazar el criterio clínico; decidir sin supervisión humana; uso en pediatría (< 16 años); uso clínico real
  sin validación local y aprobación del comité clínico y de ética.

## Entradas (13 variables al ingreso)
Sexo, edad, trauma, motivo de consulta (19 categorías clínicas), estado mental (AVPU), dolor, intensidad
del dolor (0–10), PAS, PAD, FC, FR, temperatura, saturación de O₂. No usa diagnóstico, disposición ni tiempos
(se eliminaron por **fuga de datos**: solo existen después del triaje). El **modo de llegada se eliminó** (proxy de la selección prehospitalaria, sin aporte medible con datos reales; ver `REGISTRO_CAMBIOS.md`). El sexo se mantiene como entrada del modelo, no de las reglas, y se audita (`src/auditoria.py`).

## Datos y partición
7 129 registros → 7 117 tras limpieza. Partición estratificada por KTAS: 4 981 entrenamiento / 1 068 validación /
1 068 prueba. El `scaler` se ajusta solo con entrenamiento. Ver `DATA_CARD.md`.

## Métricas (conjunto de prueba, 1 068 pacientes) — **indicativas**
El dataset se usa completo como un todo y la prueba contiene casi-copias de registros de entrenamiento (ver `EVALUACION_CRITICA.md`): estas cifras describen el comportamiento
del sistema, no su desempeño clínico ni su generalización.

| Métrica del Random Forest solo | Valor |
|---|---|
| Accuracy / accuracy balanceada | 0.953 / 0.928 |
| F1 macro | 0.948 |
| Kappa ponderado cuadrático | 0.954 |
| AUC-ROC (uno contra todos) | 0.997 |
| Error medio / acierto ±1 nivel | 0.06 niveles / 99.2 % |

**Random Forest solo y con reglas v2 (nivel más probable):** accuracy 0.953 y 0.923; graves subestimados 5.6 % y 4.6 %; reglas activas en 8.3 % de los casos.
**Por nivel (recall):** KTAS 1 = 0.87 (solo 23 casos), KTAS 2 = 0.95, KTAS 3 = 0.95, KTAS 4 = 0.96, KTAS 5 = 0.90.

**Referencias independientes del dataset completo.** Con **solo los 1 267 registros reales** (validación cruzada 5×3, sin fuga) la exactitud es ≈ 0.70 (regresión logística, RF y boosting empatan).
Enfermería frente al experto: 85.3 % de acuerdo y 18.3 % de graves subestimados (IC95 13.8–23.2 %). La afirmación anterior «0.947 en originales frente a 0.967 en sintéticos» se retiró: no era evidencia independiente.

**Equidad (prueba, sistema completo).** Exactitud 0.886 en mujeres y 0.902 en hombres; subtriaje de graves 0 % en ambos. Por edad: <40 años 0.927 (solo 15 graves), 40–64 0.892, ≥65 0.870. Detalle en `auditoria_subgrupos.json`.

## Variables más influyentes
Motivo de consulta (0.163), edad (0.107), estado mental (0.102), PAS (0.098), FC (0.097), saturación (0.091).

## Explicabilidad
SHAP (`TreeExplainer`, vista técnica) por paciente con datos completos: contribución de cada variable a la probabilidad de caso grave (KTAS 1–2) según el Random Forest.

## Núcleo de decisión actual (`src/modelo.py`, `src/decision.py`, `src/calibrar.py`)
El Random Forest sigue siendo la base, pero el sistema ya no «elige el nivel más probable»:

1. **Estimador:** promedio de probabilidades del Random Forest y la red neuronal (MLP, NumPy). Se eligió en la validación: error logarítmico 0.182 frente a 0.273 del Random Forest solo.
2. **Datos faltantes:** cada signo vital no medido se completa con los de los 40 pacientes de entrenamiento más parecidos en lo medido (`models/referencia.npz`); se promedian las probabilidades de esos 40 escenarios.
3. **Reglas como probabilidad:** si una regla clínica se activa, la probabilidad de los niveles menos graves se traslada al nivel exigido. Un signo no medido no activa ni descarta reglas.
4. **Decisión por costo esperado:** se asigna el nivel de menor costo, con costo de subtriaje por nivel real (5, 2.5, 1, 0.5, 0.25) y 1 por sobretriaje. El factor 0.5 sobre los pesos base se eligió en validación: el menor sobretriaje con ≤ 1 % de graves subestimados cuando faltan 1–2 signos.
5. **Rango plausible:** predicción conforme Mondrian por número de signos faltantes (0, 1–2, 3+), α = 0.05, calibrada en validación; siempre incluye el nivel asignado.
6. **Qué medir primero:** reducción esperada del costo al conocer cada signo faltante (análisis preposterior por terciles).

**Resultados en prueba (1 068 pacientes), borrando signos vitales al azar:**

| Signos borrados | Accuracy | Subtriaje | Sobretriaje | Graves subestimados | Cobertura | Niveles plausibles |
|---|---|---|---|---|---|---|
| 0 | 0.894 | 0.6 % | 10.0 % | 0.0 % | 96.0 % | 1.13 |
| 1 | 0.798 | 1.2 % | 19.0 % | 0.0 % | 95.3 % | 1.27 |
| 2 | 0.743 | 1.0 % | 24.7 % | 0.5 % | 95.3 % | 1.38 |
| 3 | 0.661 | 2.2 % | 31.7 % | 2.8 % | 96.3 % | 1.74 |
| 6 | 0.572 | 3.6 % | 39.2 % | 8.3 % | 94.0 % | 1.93 |
| *Referencia: RF + reglas, nivel más probable, datos completos* | 0.925 | 2.2 % | 5.3 % | 1.9 % | — | — |

**Lectura honesta:** con datos completos el sistema es *menos exacto* que elegir el nivel más probable pero subestima menos a los graves (0 % frente a 1.9 %); el costo es más sobretriaje (10 %). Las reglas v2, más cercanas a KTAS/CTAS, exigen un nivel más grave que el experto del dataset en 4.7 % de los casos (1.4 % con la v1). Con datos faltantes la calidad cae de forma gradual y el sistema lo dice con un rango más amplio. Con 2 signos sin medir, medir el sugerido baja el costo real medio de 0.334 a 0.212 (medir el otro: 0.283).

**Límites:** los signos se borran al azar y los datos son ≈ 82 % sintéticos, por lo que la degradación real puede ser peor; los costos son supuestos de diseño no validados clínicamente; la cobertura es promedio, no garantía por paciente; el tamaño de prueba (1 068) hace que diferencias de 0.5 % equivalgan a pocos casos; y una sola semilla.

## Componentes de apoyo (no deciden el nivel)
- **Lector de texto** (`src/lector_texto.py`): reglas léxicas en español con negaciones; detecta señales de alarma que se aplican automáticamente (el personal puede quitar una si es falso positivo). Las señales aplicadas fijan un piso de gravedad. Opcional: un LLM propone señales con esquema cerrado y solo se aceptan las del catálogo con cita literal presente en el texto.
- **Verificador de consistencia** (`src/consistencia.py`): señala datos incompatibles; no cambia el nivel.
- **Vigía** (`src/vigia.py`): plazo efectivo = plazo del nivel × (1 − P(más grave que el asignado)), con tope de 50 %; intervalos de reevaluación 15/30/60/120 min (supuestos tipo CTAS); máximo 2 avisos con enfriamiento de 10 min. **Autonomía asimétrica:** puede subir un nivel (provisional hasta confirmación), nunca lo baja solo.
- **Simulación Monte Carlo** (`src/simulacion_montecarlo.py`): 100 réplicas por política y escenario, con promedio e intervalo de confianza del 95 %; compara políticas de cola con supuestos sintéticos (llegadas Poisson, atención fija por nivel, errores de triaje con tasas medidas, riesgo estimado más alto en subestimados). En el escenario base el vigía baja la espera de los subestimados de 39.0 ± 7.5 a 23.6 ± 5.0 min respecto a ordenar por plazo, sin empeorar a los graves; ordenar solo por nivel los deja esperando 68 ± 19 min. Es una simulación, no evidencia clínica (la dirección del efecto se mantuvo en los 4 escenarios).
- **Agente e IA generativa** (`src/agente.py`): registra los pasos y redacta un resumen con plantilla; un LLM opcional solo mejora la redacción (sin nombre; descartado si cambia el nivel). No se probó contra un servicio real.

- **Detector de casos atípicos (no supervisado, `src/anomalias.py`).** Isolation Forest sobre edad, signos vitales, dolor y estado mental (lo no medido se reemplaza por la mediana: que falte un dato no hace atípico a nadie), entrenado sin el KTAS con los pacientes de `models/referencia.npz`. Marca el 2 % más raro. En el dataset completo marca el 1.9 % de los pacientes y el 40 % de los KTAS 1 (son presentaciones extremas, no errores de digitación); el sistema no subtría en ellos (0 %) pero acierta menos el nivel exacto (0.49 frente a 0.93) por sobretriaje. **Solo informa**: no cambia el nivel y no se muestra en producción. Cifras indicativas (mismo dato de entrenamiento, con huellas del dato sintético).
- **Sugerencia del motivo desde el texto (opcional, `src/encoder_motivo.py`).** Un codificador multilingüe propone la categoría del motivo solo si está claro (margen ≥ 0.10). El agente evalúa también con esa categoría y usa el nivel **más grave**; nunca baja el nivel. Evidencia (frases escritas por el equipo, n pequeño): responde ≈ 43 %, acierta ≈ 0.96, 0 errores graves en 54 + 34 frases; con texto real se espera peor. Como variable del modelo no mejora (0.695 → 0.704, dentro del ruido). Puede aumentar el sobretriaje.

## Limitaciones y advertencias
1. **Datos ≈ 82 % sintéticos**, generados a partir de 1 267 registros reales de un servicio de urgencias de Corea del Sur.
   Algunas variables sintéticas (saturación, intensidad del dolor) se generaron condicionadas al nivel KTAS, y hay casi-copias entre registros originales y sintéticos, lo que
   **infla** el desempeño respecto a pacientes reales (con solo reales ≈ 0.70). Las métricas no se deben extrapolar a otro país o centro.
2. **Sin validación clínica prospectiva.** La equidad por sexo y edad se audita en prueba (`src/auditoria.py`), pero con pocos casos en algunos subgrupos (p. ej. 15 graves menores de 40 años). El modelo aprende del nivel del experto y puede heredar sus sesgos (en datos reales, enfermería subestima más a los graves jóvenes).
3. **KTAS 1 es el nivel menos frecuente** y el de menor recall; por eso existen las reglas y los costos asimétricos.
4. **Puede subclasificar graves**, sobre todo cuando faltan muchos signos (ver tabla). Las reglas y los costos ayudan pero no lo eliminan.
5. Reglas clínicas con fuente (`REGLAS_FUENTES.md`: KTAS, CTAS, NEWS2) tomadas de artículos y escalas hermanas, no del manual oficial de KTAS; conviene contrastarlas con él y validarlas con personal clínico.
6. Fuera del rango de entrenamiento (p. ej. SpO₂ < 50 %) el modelo extrapola: la app avisa y las reglas se aplican igual.
7. No considera antecedentes, medicación, embarazo ni la impresión clínica del evaluador.
8. Prototipo sin autenticación, auditoría ni cifrado en reposo (ver arquitectura de producción propuesta).
9. El resumen redactado por IA generativa puede contener imprecisiones aunque se valide el nivel KTAS; por eso es opcional y revisable.

## Humano en el circuito
El sistema asigna el nivel solo, sin pedir una decisión. El personal puede confirmar o rechazar lo que el sistema **sube** de forma provisional, aceptar una bajada sugerida (el sistema nunca baja solo) y confirmar las señales de alarma del texto. Todo queda en el historial del paciente.

## Reproducibilidad
`python -m src.entrenar --datos dataset_7129_sintetico_v2.xlsx` reproduce el Random Forest; `python -m src.entrenar_mlp` (requiere `requirements-ia.txt`) la red neuronal;
`python -m src.calibrar --datos ...` genera `referencia.npz`, `calibracion.json` y `metricas_nucleo.json` (misma partición 70/15/15, semilla 42: la validación elige y calibra, la prueba solo mide);
`python -m src.simulacion_montecarlo` genera `docs/simulacion_montecarlo.json`. Versión fijada de scikit-learn en `requirements.txt` (el modelo serializado depende de ella).
