# DemandLab · Pronóstico de pedidos

¿Cuántas raciones debería preparar mañana una cafetería universitaria? Este experimento compara una regresión Ridge con repetir las ventas del mismo día de la semana anterior.

| Evaluación en los últimos 28 días | Error absoluto medio |
| --- | ---: |
| Referencia semanal | 6,93 pedidos |
| Ridge | **5,29 pedidos** |

[Ver cada predicción](holdout.csv) · [Inspeccionar los datos simulados](orders.csv)

## Ejecutar con Python 3.11 o 3.12

```sh
python -m pip install -r requirements.txt
python forecast.py
python -m unittest
```

Para usar tus datos, ejecuta `python forecast.py ventas.csv`. Incluye las columnas `date,orders` con fechas AAAA-MM-DD consecutivas y al menos 56 días de pedidos enteros no negativos. Cada ejecución sobrescribe holdout.csv.

## Cómo interpretar el resultado

La muestra sintética tiene 168 días, con tendencia, variación semanal y ruido. El entrenamiento reserva los últimos 28 días. Cada predicción usa el día de la semana, la tendencia temporal, el dato de hace siete días y la media de los siete días previos. Se incorporan las observaciones disponibles al cierre de cada jornada. El modelo se vuelve a ajustar con todo el historial para estimar el día siguiente.

La prueba evalúa pronósticos de un día. Una promoción, un feriado o un cambio de semestre pueden alterar el resultado. Valida con ventas reales antes de planificar compras.
