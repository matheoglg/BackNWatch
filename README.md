# BackNWatch
Detección de mala postura y somnolencia frente a la computadora con una webcam.
Proyecto del Grupo 4 para el INNOVATE: AI + IoT Challenge del Club NIoT (ESPOL).
El sistema analiza cada frame de la cámara con MediaPipe y:
- clasifica la postura en **erguida** o **inclinada** con un Random Forest entrenado con fotos
 de Roboflow y videos propios;
- detecta **ojos cerrados** con la apertura del ojo (EAR);
- avisa si la persona sigue inclinada más de 5 s o con los ojos cerrados más de 2 s.
En una siguiente fase los avisos se enviarán a un ESP32 que mueve la silla.
## Instalación
Necesitas Python 3.10 o superior.
```bash
git clone <url-del-repo>
cd <carpeta-del-repo>
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```
## Uso
```bash
python -m src.demo_vivo # demo con la webcam
python -m src.demo_vivo --camara 1 # si hay más de una cámara
python -m src.demo_vivo --video prueba.mp4 # con un video grabado
python -m src.calibrar_ear # ver el EAR en vivo y sugerir un umbral
python -m src.entrenar_postura # reentrenar el modelo de postura y ver su reporte
```
En la ventana de la demo, la tecla `q` cierra el programa.
La primera vez, si no existe `modelos/modelo_postura.pkl`, se entrena solo a partir de
`datos/puntos_postura.csv`.
## Estructura
```
modelos/ modelos de MediaPipe (.task) y el de postura (se genera al usarlo)
datos/ puntos_postura.csv: puntos extraídos de las fotos y de los videos
notebooks/ cuaderno de Colab con el entrenamiento y las 3 pruebas
src/
 rutas.py rutas del proyecto
 detectores.py carga MediaPipe y extrae puntos del cuerpo y del rostro
 postura.py medidas de postura, entrenamiento y predicción
 entrenar_postura.py reentrena el modelo y muestra el reporte de validación
 ojos.py EAR y ojos abiertos / cerrados
 calibrar_ear.py ayuda a elegir el umbral del EAR con tu cámara
 avisos.py convierte las predicciones en avisos
 demo_vivo.py demo con la webcam o con un video
```
## Recomendaciones para la demo
- Cámara de frente, a la altura de los ojos, con la cara y los hombros a la vista.
- Luz de frente, sin ventanas detrás.
- Para que detecte la inclinación, inclínate bajando la cabeza hacia la pantalla.
## Equipo
Mathias Giler · Camila Llanos · Christian Olmedo · Ariana Sarmiento
Mentor: John Carreño