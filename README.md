# BACKEND AFORO_APP

Este proyecto es el backend de la app AforoTraficoApp, donde calculamos la velocidad y el aforo de los vehículos a partir de un vídeo.

---
## Requisitos

1. Python 3.11 (versión recomendada)
2. Crear un entorno virtual (recomendado)
3. Instalar dependencias con:
```
pip install -r requirements.txt
```
---
## Crear Entorno virtual

Para asegurar que las dependencias del proyecto no entren en conflicto con otras instalaciones de Python, es recomendable crear un entorno virtual y activarlo antes de instalar los paquetes. El entorno se instalará con la versión de python que se tenga instalado, en el momento, en el sistema.

- Windows
```
python -m venv venv
venv\Scripts\activate
```
Si el sistema tieen varias versiones de Python, se puede forzar el entorno explícitamente con la version que se quiera:
````
py -3.11 -m venv venv
````
- macOS / Linux
```
python3 -m venv venv
source venv/bin/activate
```
Una vez activado, deberías ver (venv) al inicio de la línea de comandos.

---
## Modelos YOLO

Los modelos `.pt` no se incluyen en el repositorio.  
Puedes descargarlos desde la sección **Releases** y colocarlos en la raíz del proyecto.
 
---
## Ejecución del servidor

Una vez instalado todo, puedes ejecutar el script con:
```
python nombrearchivo.py
```
---
## Licencia

Este proyecto se distribuye bajo la licencia **GNU**. Consulta [LICENSE](LICENSE).
