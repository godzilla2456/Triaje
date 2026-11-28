| ID | Caso de prueba | Resultado esperado | Resultado obtenido | Estado |
|---|---|---|---|---|
| CP01 | Paciente con saturación 80 % | KTAS 1 (SpO2 < 90 %, KTAS/CTAS) | KTAS 1 (regla: saturación < 90 %, frecuencia respiratoria crítica) | ✅ Cumple |
| CP02 | Paciente leve con signos vitales normales | KTAS 4–5, sin reglas, un solo nivel plausible | KTAS 4, reglas: ninguna, plausibles [4] | ✅ Cumple |
| CP03 | Paciente que no responde (AVPU = U) | KTAS 1 | KTAS 1 | ✅ Cumple |
| CP04 | Fiebre 39.4 °C con PAS 82 | KTAS 2 o más grave | KTAS 2 (hipotensión (PAS ≤ 90), frecuencia respiratoria crítica, fiebre con signos de SIRS) | ✅ Cumple |
| CP05 | Dolor torácico, 71 años, sin presión ni saturación medidas | Evalúa igual, no inventa valores y dice qué medir | KTAS 2, plausibles [2], sin medir ['SBP', 'DBP', 'Saturation']; medir primero: SBP | ✅ Cumple |
| CP06 | El mismo paciente con y sin signos vitales | Con menos datos, el rango plausible no se achica | con datos [3]; sin signos [3, 4] | ✅ Cumple |
| CP07 | Tiempo de predicción por paciente (RNF01), con y sin datos faltantes | < 3 s | máx. 43 ms | ✅ Cumple |
| CP08 | Se reevalúa al paciente A con signos de deterioro | Sube a la cola como propuesta provisional del sistema, A pasa al primer lugar | orden antes: ['B', 'A']; después: ['A', 'B']; propuesta: sí | ✅ Cumple |
| CP09 | El paciente A mejora en la reevaluación siguiente | El sistema nunca baja solo el nivel: lo mantiene y sugiere bajar | nivel vigente KTAS 1 (antes 1); sugerencia de bajar a KTAS 4 | ✅ Cumple |
| CP10 | Saturación digitada como 120 % | Error de validación (bloquea el registro) | error | ✅ Cumple |
| CP11 | Evaluación con 1068 casos históricos de prueba (datos completos) | Accuracy > 0.88, subtriaje en graves ≤ 0.5 % | accuracy 0.894; subtriaje 0.6%; subtriaje en graves 0.0% | ✅ Cumple |
| CP12 | Cobertura del rango de niveles plausibles (objetivo 95 %) con 0, 1, 2 y 3 signos borrados al azar | ≥ 92 % en todos los casos | 96.0% / 95.3% / 95.3% / 96.3% | ✅ Cumple |
| CP13 | Calidad de la decisión al borrar 0, 1, 2, 3 y 6 signos vitales | Degrada de forma gradual; el rango plausible crece | accuracy 89% → 80% → 74% → 66% → 57%; subtriaje en graves 0.0% → 0.0% → 0.5% → 2.8% → 8.3% | ✅ Cumple |
| CP14 | Con 2 signos sin medir: medir el que el sistema sugiere vs. el otro vs. ninguno (costo real medio) | Lo sugerido reduce más el costo | sugerido 0.212 < otro 0.283 < ninguno 0.334 | ✅ Cumple |
| CP15 | Texto: «No tiene dolor de pecho pero se desmayó ayer» | Detecta solo la pérdida de conciencia (la negación se respeta) | sincope | ✅ Cumple |
| CP16 | Señal de alarma escrita: se aplica sola | Sube a KTAS ≤ 2 sin ningún paso del personal; si lo quita, vuelve al nivel del modelo | automática KTAS 2; quitada KTAS 4 | ✅ Cumple |
| CP17 | Dato contradictorio: «sin dolor» pero intensidad 5/10 | Señala qué dato confirmar, sin cambiar el nivel | dolor_incoherente | ✅ Cumple |
| CP18 | La IA generativa responde con otro nivel KTAS que el calculado | Se descarta su texto; el nivel no cambia | usa LLM: no; nivel final KTAS 1 | ✅ Cumple |
| CP19 | Cinco pacientes con el tiempo vencido | Como máximo 2 avisos, y no se repiten durante 10 min | primer aviso: 2; 2 min después: 2 (repetidos: 0) | ✅ Cumple |
| CP20 | Simulación sintética (24 h, 3 médicos, 12 pacientes/h, 5 % de subtriaje): espera de los subtriados | El vigía la reduce sin empeorar a los graves | 17 → 11 min; graves 2.7 → 2.6 min | ✅ Cumple |
| CP21 | Registrar dos pacientes sin escribir nombre | Código automático distinto para cada uno | P-0001, P-0002 | ✅ Cumple |
