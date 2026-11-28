# Registro de cambios

Cada decisión del sistema queda ligada a las versiones que la produjeron: la base de datos guarda, en `evaluaciones.extra.versiones`,
la versión del modelo, la de las reglas y el número de variables (`modelo`, `reglas`, `variables`). La vista técnica también las muestra.

## v2.6 — 2026-11-27 (aprendizaje no supervisado)
| # | Cambio | Motivo |
|---|---|---|
| 1 | Nuevo `src/anomalias.py`: **Isolation Forest** (no supervisado, sin usar el KTAS) que marca el 2 % de ingresos más raros respecto a los datos de entrenamiento. Se entrena con `python -m src.anomalias` desde `models/referencia.npz` (sin el Excel) y escribe `models/detector_atipicos.joblib` y `metricas_atipicos.json` | Avisar cuándo el modelo supervisado extrapola. Es la parte no supervisada del sistema |
| 2 | `Resultado.atipico`; versión `detector` en `versiones`; paso `detectar_atipicos` del agente; se guarda en `evaluaciones.extra.atipico`; la **vista técnica** lo muestra. **Nunca cambia el nivel** y **no aparece en producción** | Autonomía asimétrica y pantalla limpia para el personal |
| 3 | Notebook, **sección 12**: K-Means (silueta ≈ 0.14, ARI ≈ 0.05: los pacientes son un continuo, pero los 5 perfiles tienen sentido clínico), mapa 2D (PCA, 37 % de la varianza) y evaluación del detector | Evidencia y límites del enfoque no supervisado |
| 4 | Hallazgo: los atípicos son presentaciones extremas (el 40 % de los KTAS 1, casi nada de KTAS 3–5); sin subtriaje (0 %), pero exactitud 0.49 frente a 0.93 en habituales por sobretriaje. Cifras indicativas (mismo dato de entrenamiento; parte es huella del dato sintético) | Se documenta tal cual, sin presentarlo como detector de errores de digitación |
| 5 | 6 pruebas nuevas: 136 pasan, 3 se omiten | |

## v2.5 — 2026-11-27 (interfaz)
| # | Cambio | Motivo |
|---|---|---|
| 0 | El formulario arranca sin motivo de consulta («Seleccione») y **no muestra ningún nivel hasta que se elige el motivo** (antes arrancaba con «Cardíaco» y salía KTAS 1 sin haber ingresado nada). Prueba nueva | Un resultado sin datos ingresados confunde; el motivo es lo primero que se registra en triaje |
| 1 | La vista de producción ya no muestra los avisos de calidad de datos («valor extremo, confirme que está bien digitado»), «Si puede, mida primero…», «Sin medir…» ni las contradicciones entre datos; siguen en la vista técnica (`?modo=tecnico`). Los errores de valores imposibles se mantienen (bloquean el registro) | Al personal le interesa ingresar datos y ver el resultado, no cómo mejorar el modelo. El resultado (nivel y alerta clínica) no cambia. Pruebas: 131 pasan, 3 se omiten |

## v2.4 — 2026-11-26 (encoder del motivo, opcional)
| # | Cambio | Motivo |
|---|---|---|
| 0 | El experimento del encoder se une al notebook principal como **sección 11**; se añade en el notebook la celda que define `RAIZ` (clona el repositorio o pide `triaje-ia.zip`), que faltaba antes de la sección 9 | Un solo notebook para la entrega; sin esa celda la sección 9 fallaba con `NameError` |
| 1 | Nuevo `src/encoder_motivo.py` (`SugeridorMotivo`): compara el texto libre con frases de referencia en español por categoría (`paraphrase-multilingual-MiniLM-L12-v2`) y **se abstiene** si el margen sobre la segunda categoría es < 0.10 | Resultado del experimento 1c en Colab: con referencia en español y margen 0.10 responde en ≈ 43 % de las frases, acierta ≈ 0.96 y no cometió errores graves en 54 + 34 frases de prueba (escritas por el equipo; con texto real se espera peor) |
| 2 | `AgenteTriaje(..., sugeridor=...)`: si la categoría sugerida difiere de la elegida, se evalúa también con ella y **se usa el nivel más grave; nunca se baja** (autonomía asimétrica). Queda en `InformeAgente.motivo_sugerido` y `motivo_sugerido_subio`, en el motivo de la alerta ("motivo sugerido por el texto: …") y como paso `sugerir_motivo` | La categoría es entrada del modelo: una sugerencia equivocada no debe poder bajar el nivel |
| 3 | App: casilla automática "El texto sugiere el motivo «…»; se usa si da un nivel más grave" (como las señales de alarma; si el personal la quita, no se usa) | Sin pasos extra, y con control humano |
| 4 | Dependencia **opcional** (`requirements-encoder.txt`, `sentence-transformers` + torch). Sin ella el sistema funciona igual que en v2.3 (`cargar_sugeridor()` devuelve `None`) | Peso (cientos de MB) y latencia; no se exige en Streamlit Cloud |
| 5 | 4 tests nuevos con un codificador sustituto (TF-IDF) que prueban la lógica, no la calidad del Transformer: 129 pasan, 3 se omiten | La calidad real se mide en `Sistema_Triaje_v2.ipynb` (sección 11) |

**Costo conocido:** una sugerencia equivocada puede subir el nivel sin necesidad (algo más de sobretriaje). El encoder **no** entra como variable del modelo (experimento 2: 0.695 → 0.704, dentro del ruido) ni puede bajar niveles.

## v2.3 — 2026-11-26 (simulación)
| # | Cambio | Motivo |
|---|---|---|
| 1 | `src/simulador.py` → `src/simulacion_montecarlo.py` y `docs/simulacion.json` → `docs/simulacion_montecarlo.json` | Es un método Monte Carlo (réplicas aleatorias independientes) y así se llama en el sílabo y en las exposiciones |
| 2 | 100 réplicas por política (antes 20) y **intervalo de confianza del 95 %** en las métricas principales | Un Monte Carlo debe informar la incertidumbre del promedio. Los valores cambiaron un poco: vigía 39.0 → 23.6 min (antes 39 → 22) |
| 3 | Nueva sección 11 en `notebooks/Sistema_Triaje_v2.ipynb` (experimentos 1a, 1b, 1c y 2; antes en un notebook aparte) | Evaluar un encoder preentrenado multilingüe para el motivo de consulta (RA2.2); no forma parte de la app. Resultados en Colab: categorías 0.946; español 0.62 frente a 0.00 de palabras clave (falla en pecho y respiración); nivel KTAS 0.695 → 0.704 (ruido ±0.013). No se integra como variable del modelo (ver v2.4 para su uso como sugerencia que solo sube). El 1c prueba frases de referencia en español y abstención |

## v2.2 — 2026-11-26 (interfaz)
| # | Cambio | Motivo |
|---|---|---|
| 1 | Las señales de alarma del texto se **aplican solas**; se muestran como «Señal detectada: …» (casilla marcada que se puede quitar si es falso positivo). El agente recibe `descartadas` en lugar de `confirmadas` | Cada segundo cuenta en el triaje; confirmar era un paso innecesario. La IA solo sube el nivel, nunca lo baja |
| 2 | El campo «Nombre del paciente (opcional)» ya no muestra texto de ayuda; el código P-0001 se asigna igual | Detalle técnico que no debe verse en producción |
| 3 | Nombres de nivel: 1 Inmediato, 2 Emergencia, 3 Urgente, 4 Menos urgente, 5 No urgente (antes «Resucitación», «Urgencia», «Urgencia menor») | Lenguaje de urgencias en español |
| 4 | Título (pestaña y menú lateral, también en producción): «Triaje · Urgencias», sin emoji | Imagen más sobria |

## v2.1 — 2026-11-25 (versión de modelo `rf+mlp@2026-11-26`, reglas 2.0, 13 variables)

### Cambios
| # | Cambio | Motivo | Evidencia |
|---|---|---|---|
| 1 | **Se elimina el modo de llegada** (14 → 13 variables; formulario, modelo, resumen, SHAP) | Proxy de la selección prehospitalaria; no es una característica clínica del paciente | Ablación con solo reales: −0.2/0.0 pts de exactitud (ruido). Con todo el dataset, el RF solo baja de 0.963 a 0.953 en prueba y el sistema de 0.944 a 0.915 (con las mismas reglas v1) |
| 2 | **Sexo se mantiene** como entrada del modelo, sin uso en reglas, con auditoría por sexo (`src/auditoria.py`) | Puede haber diferencias de cuadro clínico; no se demostró ninguna, pero tampoco daña | Exactitud 0.886 (mujeres) y 0.902 (hombres); subtriaje de graves 0 % en ambos |
| 3 | **Reglas v2 con fuente** (`docs/REGLAS_FUENTES.md`): dolor y SpO₂ < 90 % → nivel 1; SpO₂ < 92 % → nivel 2; FR ≥ 25 o ≤ 8; PAS ≤ 90; FC ≤ 40; fiebre ≥ 38.5 °C con FC > 90 y FR > 20 (reemplaza T ≥ 40 °C) | Que cada umbral se pueda defender con KTAS, CTAS o NEWS2 | Ver «Efecto» abajo |
| 4 | Se reentrenan RF y MLP con las 13 variables, con el dataset completo (partición 70/15/15, semilla 42) y se recalibran costos y rangos | Consecuencia de 1 y 3 | `models/*.json` |
| 5 | Versión de modelo, reglas y variables en cada resultado y en la base de datos | Trazabilidad | `tests/test_modelo_y_reglas.py` |
| 6 | Se corrige la afirmación «0.947 en originales frente a 0.967 en sintéticos» | No era evidencia independiente (casi-copias entre originales y sintéticos) | `docs/EVALUACION_CRITICA.md` |
| 7 | Se mantiene RF+MLP (se evaluó cambiar a boosting o logística) | Sin beneficio demostrado al entrenar con todo el dataset | `docs/EVALUACION_CRITICA.md` |

### Efecto medido (1 068 casos de prueba; **indicativo**, el dataset completo se usa como un todo)
| Indicador | v2.0 (antes) | v2.1 (ahora) |
|---|---|---|
| Exactitud del modelo solo (RF) | 0.963 | 0.953 |
| Exactitud del sistema completo, datos completos | 0.944 | 0.894 |
| Sobretriaje del sistema, datos completos | 5.1 % | 10.0 % |
| Subtriaje del sistema (total) | 0.5 % | 0.6 % |
| Graves subestimados, datos completos | 0.0 % | 0.0 % |
| Graves subestimados con 2 / 3 / 6 signos borrados | 0.5 % / 1.4 % / 7.4 % | 0.5 % / 2.8 % / 8.3 % |
| Reglas activadas | 5.9 % | 8.3 % |
| Casos con un solo nivel plausible (datos completos) | 96.2 % | 87.5 % |
| Cobertura del rango (0, 1, 2, 3 signos borrados) | 97.4 / 97.0 / 94.6 / 97.8 % | 96.0 / 95.3 / 95.3 / 96.3 % |

**Lectura honesta.** La seguridad en los graves no empeora con datos completos; el costo es sobretriaje. La caída de exactitud del sistema (0.944 → 0.894) tiene dos causas medidas
con el mismo modelo de 13 variables: **quitar el modo de llegada y reentrenar** la lleva a 0.915 (con las reglas v1), y **las reglas v2** a 0.894. Es decir, unos 3 puntos vienen de la
variable eliminada y unos 2 de las reglas más estrictas. Que el modo de llegada pese más con todo el dataset que con solo los reales (donde su efecto es nulo) sugiere
que, en la parte sintética, esa variable arrastra señal propia del generador de datos y no del paciente. Eso es lo esperado si es un proxy y no una característica clínica.
Sobre las reglas: sobre todo «responde solo al dolor → nivel 1» (170 casos, 76 % etiquetados como menos graves por el experto, la mayoría nivel 2) y «SpO₂ < 90 % → nivel 1» (140 casos, 63 % menos graves).
Las fuentes (KTAS, CTAS) apoyan el nivel 1, pero los expertos del dataset lo usaron menos. Si el equipo prefiere
coincidir con las etiquetas del dataset, ambas reglas se pueden volver al nivel 2 cambiando dos líneas de `src/reglas.py` (y regenerando modelos y métricas).

### Archivos afectados
`src/preprocesamiento.py`, `src/reglas.py`, `src/modelo.py`, `src/db.py`, `src/explicabilidad.py`, `src/agente.py`, `src/demo.py`, `src/entrenar_mlp.py`,
`src/auditoria.py` (nuevo), `app/app.py`, `models/*`, `data/muestra_prueba.csv`, pruebas, `docs/*`.

## v2.0 — 2026-11-22/23
Replanteo del núcleo: decisión por costo esperado, datos faltantes por vecinos, rango plausible (conformal), valor de la información, vigía de la cola,
autonomía asimétrica, lector de texto con negaciones, verificador de consistencia, simulador, UI de producción con vista técnica.
