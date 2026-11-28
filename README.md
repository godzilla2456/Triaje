# Sistema de apoyo al triaje — KTAS 1–5 con datos incompletos

Herramienta de **apoyo a la decisión** para el ingreso a urgencias. Estima el nivel **KTAS 1–5** de un paciente aunque falten
signos vitales, dice **qué tan seguro está y qué medir primero**, y vigila la **cola de atención** para que nadie se quede esperando de más.
Proyecto del curso *Inteligencia Artificial: Principios y Técnicas* — UPAO, 2026.

> ⚠️ **No es un dispositivo médico.** Es un prototipo académico entrenado con un dataset mayormente sintético.
> No usar con pacientes reales sin validación clínica local. No ingrese datos reales de pacientes en la demo.

> **Vista de producción y vista técnica.** Por defecto la app muestra solo lo que necesita el personal: formulario, nivel KTAS y cola.
> Para presentar la parte de IA (probabilidades, razonamiento del agente, métricas, simulación, demostración) abre la app con
> `?modo=tecnico` al final de la dirección, por ejemplo `https://tu-app.streamlit.app/?modo=tecnico`.

## Qué hace la IA (y por qué cada pieza está ahí)
| Pieza | Qué hace | Por qué |
|---|---|---|
| **Estimador** (`src/modelo.py`) | Probabilidad de cada nivel KTAS con Random Forest + red neuronal (elegido en validación por menor error de probabilidad). Si faltan signos vitales, los «completa» con los de los 40 pacientes de referencia más parecidos y promedia: razona con información incompleta sin inventar un dato. | El triaje real no espera a tener todos los signos. |
| **Decisión por costo** (`src/decision.py`) | No elige el nivel más probable: elige el de menor *costo esperado*. Quedarse corto con un paciente grave cuesta mucho más que sobreestimar. | Un error hacia abajo es más peligroso que uno hacia arriba. |
| **Rango plausible** (`src/calibrar.py`) | Predicción conforme (95 %) por grupo de datos faltantes: «compatible con KTAS 3–4». El rango crece cuando falta información. | Admite sus límites en lugar de mostrar una confianza falsa. |
| **Qué medir primero** | Valor de la información: qué signo faltante reduciría más el costo esperado. | La interacción con el personal solo ocurre cuando aporta. |
| **Lector de texto** (`src/lector_texto.py`) | Busca señales de alarma en lo escrito (dolor de pecho, desmayo, convulsión…) con negaciones («sin dolor de pecho»). Se aplican **automáticamente** (suben el nivel sin pasos extra) y el personal puede quitar una si es un falso positivo; la IA solo sube, nunca baja. Un LLM opcional puede proponer más señales con esquema cerrado y cita verificable. | Cada segundo cuenta en el triaje: aprovecha lo que el personal ya escribe sin pedirle confirmar. |
| **Verificador de consistencia** (`src/consistencia.py`) | Señala datos que no cuadran («sin dolor» con intensidad 5, pulso mayor que la presión sistólica…). No cambia el nivel. | Detecta errores de digitación y hallazgos reales. |
| **Reglas clínicas** (`src/reglas.py`) | Piso de seguridad con fuente para cada umbral (KTAS, CTAS, NEWS2; ver `docs/REGLAS_FUENTES.md`): no responde o solo al dolor y SpO₂ < 90 % → nivel 1; SpO₂ < 92 %, PAS ≤ 90, FC > 130 o ≤ 40, FR ≥ 25 o ≤ 8, fiebre ≥ 38.5 °C con FC > 90 y FR > 20 → nivel ≤ 2. Un signo no medido no activa ni descarta nada. | Red de seguridad independiente del modelo. |
| **Vigía de la cola** (`src/vigia.py`, `src/cola.py`) | Acorta el plazo de espera de quien podría estar más grave de lo asignado, avisa cuándo volver a medir (cada 15/30/60/120 min según nivel) y muestra como máximo 2 avisos, sin repetirlos por 10 min. | La prioridad cambia mientras el paciente espera. |
| **Autonomía asimétrica** (`src/db.py`) | El sistema puede **subir** un nivel (queda provisional hasta que el personal confirme o rechace) pero **nunca baja uno solo**: solo sugiere. | La IA analiza; la autoridad clínica es del personal. |
| **Casos atípicos** (`src/anomalias.py`) | Aprendizaje **no supervisado** (Isolation Forest, sin usar el KTAS): marca el 2 % de ingresos más raro respecto a los datos de entrenamiento. Solo queda en el registro y en la vista técnica; **no cambia el nivel** ni se muestra al personal. | Avisa cuándo el modelo extrapola y sus probabilidades son menos confiables. |
| **Agente** (`src/agente.py`) | Orquesta los pasos, deja un registro y redacta un resumen (plantilla; LLM opcional que no puede cambiar el nivel ni recibe el nombre). | Trazabilidad. |

![Arquitectura](docs/arquitectura_prototipo.png)

## Pantallas de la app
| Pantalla | Qué ve el personal |
|---|---|
| **Triaje del paciente** | Formulario con signos vitales opcionales; el nivel y su rango aparecen **en vivo**, junto con «mida primero…», las señales del texto por confirmar y los datos por revisar. Código de paciente automático (el nombre es opcional). |
| **Cola de atención** (se llena con pacientes ficticios si está vacía; `TRIAJE_DEMO_AUTO=0` lo desactiva) | Orden dinámico, estados por vencer / vencido, «medir de nuevo», propuestas del sistema para confirmar o rechazar, reevaluación con signos opcionales, historial. |
| **Métricas y simulación** (solo `?modo=tecnico`) | Resultados con datos faltantes, valor de la información y simulación de políticas de cola. |

## Ejecutar (3 comandos)
```bash
git clone https://github.com/<tu-usuario>/triaje-ia.git && cd triaje-ia
pip install -r requirements.txt
streamlit run app/app.py
```

## Sugerencia del motivo desde el texto (opcional)
Con `pip install -r requirements-encoder.txt` (pesado, incluye torch) un encoder multilingüe propone la categoría del motivo a partir del texto libre
(`src/encoder_motivo.py`). El sistema evalúa también con esa categoría y usa el nivel **más grave; nunca baja el nivel**. Sin esa instalación todo funciona igual.
Evidencia y límites: sección 11 de `notebooks/Sistema_Triaje_v2.ipynb` y `docs/EVALUACION_CRITICA.md`.

## Base de datos (Supabase o SQLite)
- **Sin configuración** la app guarda en SQLite local (`data/triaje.db`, ignorado por Git). Es temporal en la nube.
- **Con Supabase** (PostgreSQL gratis) los pacientes y su historial persisten. Copia `.streamlit/secrets.toml.example` a
  `.streamlit/secrets.toml` y completa tus datos (**nunca se sube a GitHub**). En Streamlit Cloud se pegan en *Advanced settings → Secrets*.
- Si Supabase no responde, la app sigue con SQLite y lo avisa. Las bases creadas antes se migran solas (columna `extra`).
- Las tablas se crean con *Row Level Security* activo.

## Pruebas automáticas
```bash
pip install -r requirements-dev.txt
python -m pytest -v               # 136 pruebas (+3 opcionales contra PostgreSQL)
python scripts/tabla_casos.py > docs/casos_de_prueba.md   # 21 casos: esperado vs obtenido
python -m src.calibrar --datos ruta/dataset_7129_sintetico_v2.xlsx   # recalibra costos y rangos
python -m src.simulacion_montecarlo   # simulación Monte Carlo de la cola (docs/simulacion_montecarlo.json)
python -m src.auditoria --datos ruta/dataset_7129_sintetico_v2.xlsx   # desempeño por sexo y edad
```

## Resultados (1 068 pacientes de prueba, **indicativos**)
El dataset se usa completo como un todo (reales y sintéticos unidos), por lo que estas cifras muestran el comportamiento del sistema, no su desempeño clínico:
hay casi-copias entre registros de entrenamiento y de prueba (ver `docs/EVALUACION_CRITICA.md`).

**Con datos completos** el sistema acierta el nivel en **89.4 %**, con **0 %** de graves subestimados y 0.6 % de subtriaje total.
El Random Forest solo acierta 95.3 %. La diferencia es deliberada: las reglas con fuente y los costos asimétricos aceptan **más sobretriaje (10 %)
a cambio de no subestimar a los graves**.

| Signos vitales borrados al azar | 0 | 1 | 2 | 3 | 6 |
|---|---|---|---|---|---|
| Accuracy | 89 % | 80 % | 74 % | 66 % | 57 % |
| Graves subestimados | 0 % | 0 % | 0.5 % | 2.8 % | 8.3 % |
| Cobertura del rango plausible (objetivo 95 %) | 96 % | 95 % | 95 % | 96 % | 94 % |
| Niveles plausibles en promedio | 1.13 | 1.27 | 1.38 | 1.74 | 1.93 |

Con 2 signos sin medir, medir el que el sistema sugiere baja el costo real medio de 0.334 a 0.212 (medir el otro: 0.283).
**Lo que esto no demuestra:** los signos se borran al azar y el dataset es ≈ 82 % sintético; en la realidad lo que falta no falta al azar.
Con solo los 1 267 registros reales, la exactitud validada por validación cruzada es ≈ 0.70, frente al 85 % de acuerdo entre enfermería y experto.
Por sexo (mujeres 88.6 %, hombres 90.2 %) y edad el rendimiento es similar (`docs/auditoria_subgrupos.json`).

**Simulación Monte Carlo de la cola (sintética, supuestos en `src/simulacion_montecarlo.py`):** cada política se simula en 100 réplicas independientes
(llegadas Poisson, nivel y errores de triaje al azar, mismas semillas para todas las políticas) y se informa el promedio con su intervalo de confianza del 95 %.
Con 3 médicos y 12 pacientes por hora, el vigía baja la espera de los pacientes subestimados de **39.0 ± 7.5 a 23.6 ± 5.0 min** respecto a ordenar solo por plazo,
sin empeorar a los graves (2.8 ± 0.1 min frente a 2.9 ± 0.2); ordenar solo por nivel los deja esperando 68 ± 19 min. Con más carga o menos médicos la dirección
se mantiene, pero la diferencia se estrecha (194 ± 15 a 163 ± 14 min con 16 pacientes por hora). Son supuestos propios, no evidencia clínica.

## Estructura del repositorio
```
app/app.py              app web (Streamlit): ingreso en vivo, cola, vista técnica
src/modelo.py           estimador: datos faltantes, reglas como masa de probabilidad, rango plausible, valor de la información
src/decision.py         matriz de costos asimétricos, decisión por costo esperado, conjunto plausible
src/calibrar.py         elige estimador y costos, calibra el rango (validación) y mide (prueba)
src/lector_texto.py     señales de alarma del texto, con negaciones; extractor LLM opcional con esquema cerrado
src/consistencia.py     verificador de contradicciones entre datos
src/vigia.py            plazos efectivos, intervalos de reevaluación, política de avisos, autonomía asimétrica
src/simulacion_montecarlo.py   simulación Monte Carlo de políticas de cola
src/cola.py             orden de la cola (KTAS 1–2 primero; el resto por plazo efectivo)
src/agente.py           orquesta los pasos, resumen y LLM opcional
src/reglas.py           reglas clínicas de seguridad, con fuente por umbral
src/auditoria.py        desempeño por sexo y edad
src/anomalias.py        detector de casos atípicos (Isolation Forest, no supervisado)
src/encoder_motivo.py   sugerencia opcional del motivo desde el texto (encoder)
src/preprocesamiento.py limpieza, categorías clínicas, validación
src/db.py               Supabase (PostgreSQL) o SQLite; propuestas provisionales
src/explicabilidad.py   SHAP (vista técnica)
src/red_neuronal.py     red neuronal con NumPy;  src/entrenar*.py  entrenamiento
models/                 modelos, referencia.npz (pacientes de referencia), calibracion.json, métricas
tests/ docs/ notebooks/ data/
```

## Limitaciones
- Dataset ≈ 82 % sintético (`docs/DATA_CARD.md`): el desempeño real puede ser menor. Las métricas de datos faltantes usan borrado al azar.
- Los costos del subtriaje (5, 2.5, 1, 0.5, 0.25 por nivel real; sobretriaje 1) y los plazos son **supuestos de diseño**; se eligieron con el conjunto de validación, pero no los validó personal clínico.
- El rango plausible tiene cobertura media ≈ 95 % *en promedio*, no por paciente ni por subgrupo.
- La simulación usa llegadas Poisson, tiempos fijos y errores de triaje sintéticos.
- El lector de texto usa reglas léxicas del español: no entiende todo lo que se puede escribir. La IA generativa es opcional y no se probó contra un servicio real (solo respuestas simuladas).
- Entrenado con pacientes ≥ 16 años: **no usar en pediatría**. Sin autenticación ni cifrado en reposo.

Ver `docs/MODEL_CARD.md`, `docs/DATA_CARD.md`, `docs/REGLAS_FUENTES.md`, `docs/EVALUACION_CRITICA.md` y `docs/REGISTRO_CAMBIOS.md`.

## Autores
Arreátegui Gutiérrez Fabricio André · Chafloque Young Alexandra Ximena · Facundo Javier Laredo Cuba ·
Quevedo Alayo Tatiana Antonella · Tarazona Aransáenz Andrea Alejandra — Docente: Ing. Sagastegui Chigne, Hernan.

## Licencia
MIT (ver `LICENSE`).
