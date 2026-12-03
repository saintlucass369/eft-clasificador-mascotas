# data/

## Contenido
| Archivo / carpeta | Qué es |
|---|---|
| `images/` | Las **1.140 imágenes** de la variante (190 por raza × 6 razas), copiadas sin modificar desde el dataset oficial |
| `splits.csv` | Partición usada en el proyecto: `archivo, clase, split` (train / val / test). La genera el notebook con `SEED = 1102` |

## Origen
**The Oxford-IIIT Pet Dataset** (Parkhi, Vedaldi, Zisserman y Jawahar, 2012), del Visual Geometry Group de la Universidad de Oxford.
- Sitio oficial: https://www.robots.ox.ac.uk/~vgg/data/pets/
- Imágenes: https://thor.robots.ox.ac.uk/pets/images.tar.gz
- Espejo en Kaggle: https://www.kaggle.com/datasets/tanlikesmath/the-oxfordiiit-pet-dataset
- Licencia: Creative Commons Attribution-ShareAlike 4.0

## Criterio de selección (variante propia)
1. Se toman 6 de las 37 razas: `Bombay`, `newfoundland`, `samoyed`, `great_pyrenees`, `Russian_Blue` y `Sphynx`.
2. La raza sale del nombre del archivo, quitando el número final (`great_pyrenees_12.jpg` → `great_pyrenees`).
3. De cada raza se toman **las primeras 190 imágenes en orden alfabético de nombre de archivo**. Es la misma regla de EP1 y EP2.

Si la carpeta `images/` no existe, el notebook descarga el dataset oficial y aplica esta misma regla.
