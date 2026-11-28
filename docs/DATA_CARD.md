# Ficha de los datos (Data Card)

## Origen
Dataset de triaje de un servicio de urgencias de Corea del Sur con la escala **KTAS** (Korean Triage and Acuity Scale).
*[Completar con la cita formal del dataset original que ya usan en el informe.]*

| Parte | Registros | % |
|---|---|---|
| Originales | 1 267 | 17.8 % |
| **Sintéticos** | **5 862** | **82.2 %** |
| Total | 7 129 | 100 % |

Generación sintética (hoja *Metodologia* del archivo): `NRS_pain` y `Saturation` se muestrearon de forma condicional
según KTAS, Pain, Mental e Injury. La columna `_Data_type` distingue ORIGINAL de SYNTHETIC.

## Variable objetivo
`KTAS_expert` (1 = resucitación … 5 = no urgente), asignada por expertos. Distribución (7 129 registros):
KTAS 1 = 158 (2.2 %), KTAS 2 = 1 290 (18.1 %), KTAS 3 = 2 655 (37.2 %), KTAS 4 = 2 627 (36.9 %), KTAS 5 = 399 (5.6 %).

## Variables de entrada (13)
| Variable | Tipo | Notas |
|---|---|---|
| Sex | categórica | 1 mujer, 2 hombre |
| Age | numérica | 16–97 años (solo adultos) |
| Injury | categórica | 1 no, 2 sí |
| Chief_complain | texto libre → 19 categorías clínicas | agrupación por palabras clave (`src/preprocesamiento.py`) |
| Mental | ordinal | 1 alerta, 2 voz, 3 dolor, 4 no responde |
| Pain, NRS_pain | binaria, 0–10 | NRS = 0 si no hay dolor |
| SBP, DBP, HR, RR, BT, Saturation | numéricas | signos vitales |

## Variables eliminadas
`Record_ID`, `Group`, `Arrival mode` (modo de llegada: proxy de la selección prehospitalaria, sin aporte medible con datos reales), `Patients number per hour`, `Diagnosis in ED`, `Disposition`, `Length of stay_min`,
`KTAS duration_min`, `Error_group`, `mistriage`, `_Data_type`, y `KTAS_RN` (el nivel asignado por enfermería, que sería
una pista casi directa de la respuesta). Se eliminaron por **fuga de datos** o por ser metadata.

## Limpieza
Duplicados exactos (9 filas), consistencia Pain/NRS_pain, filtrado de valores fisiológicamente extremos (3 filas), imputación por
mediana de signos vitales faltantes (p. ej. saturación faltante en 9.8 % de las filas) y codificación del motivo.

## Sesgos y riesgos conocidos
- Población de un solo país y un solo servicio; no representa la población peruana.
- Predominio de KTAS 3–4 (74 %); KTAS 1 y 5 están subrepresentados.
- Parte de los valores sintéticos depende del nivel KTAS (riesgo de circularidad): `Saturation` y `NRS_pain` se muestrearon condicionados al KTAS.
- `Saturation` falta en el 55 % de los originales. Alrededor del 25 % de los originales tiene una copia exacta en los sintéticos con el mismo KTAS: las métricas de prueba con el dataset completo no son independientes (ver `EVALUACION_CRITICA.md`).
- El nivel del experto también tiene sesgos: en los datos reales, enfermería subestima 18.3 % de los graves (25.9 % en menores de 40 años, con pocos casos).
- Las categorías de motivo se formaron por palabras clave: puede haber clasificaciones erróneas.
- No hay variables de raza, ingreso ni seguro. Sexo y edad se auditan por subgrupo (`docs/auditoria_subgrupos.json`).

## Qué se publica en el repositorio
Solo `data/muestra_prueba.csv` (1 068 filas del conjunto de prueba, sin normalizar). El dataset completo no se sube.
