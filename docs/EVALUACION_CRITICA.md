# Evaluación crítica del diseño (2026-11-25)

Revisión de cada decisión del sistema con el mismo criterio: ¿aporta valor clínico?, ¿introduce sesgo o atajos estadísticos?, ¿debe influir en la evaluación?
Los análisis se hicieron sin modificar el sistema; los scripts no se incluyen en el repositorio.

## Qué puede y qué no puede demostrar el dataset
| Hallazgo | Consecuencia |
|---|---|
| `Saturation` y `NRS_pain` sintéticos se generaron condicionados al KTAS (hoja *Metodologia*) | Su peso en el modelo no es evidencia clínica. El NRS **real** sí es informativo (quitarlo baja ~7 pts la exactitud con solo reales). |
| `Saturation` falta en el 55 % de los registros originales | La versión sintética rellena lo que no existe en los datos reales. |
| El 25 % de los originales tiene una copia exacta en el sintético, con el mismo KTAS; 6.9 % de los sintéticos copia a un original | Las métricas de prueba no son independientes: los modelos flexibles (RF, MLP) suben de 0.70 a 0.94 al entrenar con los sintéticos, la regresión logística apenas (0.72). Es la firma de memorizar casi-copias. |
| Con **solo los 1 267 registros reales**, validación cruzada 5×3: exactitud 0.70 (logística, RF y boosting empatan) | Es la cifra honesta de lo que enseñan los datos reales. |
| Enfermería vs experto (reales): 85.3 % de acuerdo; **18.3 % de los graves subestimados** (IC95 13.8–23.2 %, n = 246) | Referencia humana. En <40 años 25.9 % (solo 27 graves). El modelo aprende del etiquetado del experto y puede heredar sus sesgos. |

Decisión del equipo: **el dataset se usa completo como un todo** (sin separar sintético y original). Por eso las métricas de prueba se reportan como **indicativas**, no como evidencia clínica ni de generalización. La validación externa sigue pendiente.

## Variables
| Variable | Decisión | Evidencia |
|---|---|---|
| Motivo de consulta | Núcleo | Quitarla: −10 pts de exactitud y el subtriaje de graves pasa de 43 % a 62–68 % (solo reales) |
| Signos vitales, estado mental | Núcleo | Criterios directos de KTAS |
| Intensidad del dolor | Se mantiene | −7 pts al quitarla (reales) |
| Saturación | Se mantiene (entrada y regla) | Efecto pequeño en reales (−0.4 a −0.5 pts), pero 55 % faltante y es criterio KTAS/CTAS |
| Edad | Se mantiene | Efecto nulo en exactitud, pero sin ella sube el subtriaje de graves (10.4 % → 13.0 %) |
| **Modo de llegada** | **Eliminada** | Efecto nulo (−0.2/0.0 pts, dentro del ruido); es un proxy de la selección prehospitalaria, no una característica del paciente |
| **Sexo** | **Se mantiene como entrada del modelo** (no entra en reglas) | Efecto nulo en exactitud y rendimiento igual por sexo (ver `docs/auditoria_subgrupos.json`); queda por si hay diferencias de cuadro clínico. No se demostró ninguna en el dataset |

## Modelos
RF, MLP y regresión logística/boosting empatan en exactitud con solo reales. El boosting calibra mejor con pocos datos reales (ECE 0.024 frente a 0.156 del RF), pero entrenando con todo el dataset RF+MLP tiene mejor exactitud y mejor verosimilitud (0.246 frente a 0.559) y la comparación es sesgada por la fuga. **Se mantiene RF+MLP**; el Transformer se descartó antes (poco volumen y estructura tabular).

## Reglas clínicas
Sobre los 1 267 originales, las reglas v1 se activaban en 5.9 % de los casos: detectaban el 88.5 % de los KTAS 1, solo 17.7 % de los KTAS 2 (sensibilidad global para graves 25 %) y tenían 98.7 % de especificidad. Son un buen piso de seguridad, no un detector general de gravedad. Ver `docs/REGLAS_FUENTES.md`.

## Criterios de evaluación
Además de la exactitud: subtriaje de graves y sobretriaje por separado, calibración (NLL, Brier), cobertura y tamaño del rango plausible, robustez ante signos vitales faltantes, desempeño por sexo y edad (`python -m src.auditoria`), y comparación con la línea base humana.

## Encoder para el motivo de consulta (experimento en Colab, 2026-11-26)
- 1a: predecir la categoría desde el vector 0.946 (azar 0.185): el encoder captura la estructura del dataset, pero sus frases están en inglés.
- 1b: con 34 frases en español, el encoder solo con prototipos en inglés acierta 0.62 (palabras clave del proyecto 0.00) y falla justo en pecho, respiración y desmayo.
- 1c: con frases de referencia en español y abstención, margen 0.10: responde 43–53 %, acierta 0.92–0.96, 0 errores graves (n pequeño: ≈ 18–24 respuestas por conjunto; las frases las escribió el mismo equipo).
- 2: como variable del modelo de nivel no mejora (0.695 → 0.704, error estándar ≈ 0.013).
- **Decisión (v2.4):** no entra como variable; se usa como sugerencia opcional que solo puede subir el nivel (el agente toma el más grave). Debe validarse con texto real de urgencias antes de confiar en ella.

