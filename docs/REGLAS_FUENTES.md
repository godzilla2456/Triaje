# Reglas clínicas de seguridad y sus fuentes (versión 2.0, 2026-11-25)

Las reglas son un **piso de seguridad**: si se activa alguna, el sistema nunca asigna un nivel menos grave que el exigido. No aprenden de datos; se
escribieron a mano en `src/reglas.py` (tabla `FUENTES`). Un signo vital no medido no activa ni descarta ninguna regla.

| Regla | Nivel mínimo | Umbral en el código | Fuente |
|---|---|---|---|
| No responde (AVPU = U) | 1 | `Mental == 4` | KTAS: respuesta solo al dolor o GCS 3–8 = nivel 1; CTAS: GCS 3–9 = nivel 1 |
| Responde solo al dolor (AVPU = P) | 1 | `Mental == 3` | KTAS: «response to pain» = nivel 1 |
| SpO₂ < 90 % | 1 | `Saturation < 90` | KTAS y CTAS: dificultad respiratoria grave (SpO₂ < 90 %) = nivel 1 |
| SpO₂ < 92 % | 2 | `Saturation < 92` | KTAS y CTAS: dificultad respiratoria moderada (SpO₂ < 92 %) = nivel 2 |
| Hipotensión | 2 | `SBP ≤ 90` | NEWS2: PAS ≤ 90 mmHg puntúa 3 (máximo). KTAS/CTAS describen «hipotensión» sin cifra |
| Frecuencia cardíaca crítica | 2 | `HR > 130` o `HR ≤ 40` | NEWS2: pulso ≥ 131 o ≤ 40 lpm puntúa 3 |
| Frecuencia respiratoria crítica | 2 | `RR ≥ 25` o `RR ≤ 8` | NEWS2: FR ≥ 25 o ≤ 8 rpm puntúa 3 |
| Fiebre con signos de SIRS | 2 | `BT ≥ 38.5` y `HR > 90` y `RR > 20` | KTAS y CTAS: fiebre con ≥ 3 criterios de SIRS (o aspecto séptico) = nivel 2. El 4.º criterio (leucocitos) no se mide en triaje |

## Referencias
- Kim SW, Kim YW, Min YH, Lee KJ, Choi HJ, Kim DW, Jo YH, Lee DK. *Development and Validation of Simple Age-Adjusted Objectified Korean Triage and Acuity Scale for Adult Patients Visiting the Emergency Department.* Yonsei Med J. 2022;63(3):272–281. doi:10.3349/ymj.2022.63.3.272 (tabla de criterios de primer orden de KTAS).
- Ministry of Health and Long-Term Care, Ontario — Emergency Health Services Branch. *Prehospital Canadian Triage & Acuity Scale (Prehospital CTAS) Field Reference Guide*, v1.0 (modificadores de primer orden: SpO₂, GCS, estabilidad hemodinámica, temperatura).
- Royal College of Physicians. *National Early Warning Score (NEWS2)*, 2017 (valores que puntúan 3 en cada parámetro).

## Qué cambió respecto a la versión 1 y por qué
| Antes (v1, ilustrativa) | Ahora (v2) | Motivo |
|---|---|---|
| Responde solo al dolor → nivel 2 | → nivel 1 | KTAS lo ubica en nivel 1 |
| SpO₂ < 90 % → nivel 2 | → nivel 1; y SpO₂ < 92 % → nivel 2 | KTAS/CTAS: < 90 = 1, < 92 = 2 |
| PAS < 90 | PAS ≤ 90 | NEWS2 |
| FC > 130 o < 40 | FC > 130 o ≤ 40 | NEWS2 |
| FR ≥ 30 o < 8 | FR ≥ 25 o ≤ 8 | NEWS2; el 30 no tenía respaldo |
| T ≥ 40 °C (aislada) | Eliminada; sustituida por fiebre ≥ 38.5 °C con FC > 90 y FR > 20 | Ninguna escala de triaje usa la fiebre aislada como criterio de nivel 2; KTAS/CTAS exigen signos de SIRS |

## Limitaciones
- No se pudo consultar el manual oficial de KTAS (Sociedad Coreana de Medicina de Emergencias): las cifras provienen de artículos que lo citan y de escalas hermanas. **Conviene contrastarlas con el manual oficial antes de citarlas en el informe.**
- NEWS2 es una escala de deterioro intrahospitalario, no de triaje; se usa como respaldo para los umbrales de PAS, FC y FR, para los que KTAS/CTAS solo dan descripciones.
- **Efecto sobre el dataset:** estas reglas, más cercanas a las fuentes, exigen un nivel más grave que el experto del dataset con más frecuencia (4.7 % de los casos frente a 1.4 % con la v1). En particular, «responde solo al dolor» y «SpO₂ < 90 %» se etiquetaron mayormente como nivel 2 en el dataset (ver `docs/REGISTRO_CAMBIOS.md`). Es sobretriaje, no subtriaje.
