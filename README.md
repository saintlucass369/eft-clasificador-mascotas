# EFT · Sistema de clasificación de razas de mascotas con redes neuronales

**Asignatura:** TLY1102 · Técnicas Avanzadas de Machine Learning I · Duoc UC
**Evaluación:** Evaluación Final Transversal (40 %)
**Grupo:** Jaime Alvarez, Lucas Fuentes, Victor Garay
**Docente:** Julian Corvalan
**Dataset:** The Oxford-IIIT Pet Dataset
**Variante:** 6 razas en pares de color · 190 fotos por raza · `SEED = 1102`

> Este README es el **informe técnico** del proyecto. Todas las cifras salen de la ejecución completa de `notebooks/EFT_clasificador_mascotas.ipynb` y quedaron guardadas en `models/resultados_eft.json`.

---

## Resumen

Construimos un sistema que recibe la foto de un perro o gato y sugiere su raza entre 6 opciones. Comparamos cuatro enfoques sobre los mismos datos: un MLP, una CNN sin regularización, una CNN regularizada y una ResNet18 con transfer learning.

| Modelo | Accuracy test | F1 macro | Parámetros | Brecha train−val |
|---|:---:|:---:|:---:|:---:|
| A · MLP base | 52,6 % | 0,522 | 6,42 M | 46,9 pp |
| B · CNN base | 77,2 % | 0,770 | 0,52 M | 30,3 pp |
| C · CNN mejorada | 76,3 % | 0,763 | 0,52 M | 13,3 pp |
| **D · ResNet18 transfer (final)** | **96,1 %** | **0,960** | 11,18 M | **0,7 pp** |

Lo que aprendimos en tres frases:
1. La CNN le gana al MLP porque respeta la forma de la imagen.
2. Entre las técnicas de regularización, la que más ayuda es el data augmentation.
3. Con pocas fotos, reutilizar una red preentrenada (transfer learning) supera por lejos a cualquier red entrenada desde cero.

---

## 1. Problema de negocio

Los refugios y caniles reciben a diario fotos de animales para publicarlos en adopción. Alguien tiene que mirar cada foto y llenar la ficha con la raza. Eso tiene tres costos:
- **Tiempo:** el animal tarda más en aparecer en la web.
- **Inconsistencia:** cada voluntario anota la raza a su manera.
- **Horas de personal:** se gastan en tipear en vez de en cuidar a los animales.

**Propuesta:** un clasificador que sugiere la raza con un nivel de confianza.
- Si la confianza es alta, la ficha se pre-llena sola.
- Si es baja, va a revisión humana.

El modelo es una ayuda, no el juez final.

Este proyecto es la última etapa de un trabajo de tres partes:
- **EP1:** un MLP, que llegó a ~52 % y aprendía sobre todo color.
- **EP2:** una CNN, que llegó a ~77 %.
- **EFT:** junta todo en un sistema completo, mide con rigor qué aporta cada técnica y agrega transfer learning.

## 2. Objetivos del proyecto

1. Construir un clasificador de 6 razas que generalice a fotos nuevas.
2. Comparar al menos dos enfoques de modelamiento (base vs mejorado) y justificar cuál es mejor.
3. Medir **qué técnica de regularización es más efectiva**, agregando una a la vez y con varias semillas.
4. Poner a prueba la hipótesis que traemos desde la EP1: **¿el modelo distingue por forma o solo por color?**
5. Entregar un prototipo funcional que reciba una imagen y devuelva una predicción.

## 3. KPIs

Los KPIs se definieron **antes** de entrenar. La tabla muestra el resultado del modelo final (ResNet18) y, como referencia, el de la CNN mejorada.

| KPI | Meta | ResNet18 (final) | ¿Cumple? | CNN mejorada |
|---|:---:|:---:|:---:|:---:|
| **KPI-1** Accuracy en test | ≥ 80 % | 96,1 % | ✅ | 76,3 % ❌ |
| **KPI-2** F1 de la peor raza (equidad entre razas) | ≥ 0,70 | 0,917 (samoyed) | ✅ | 0,522 ❌ |
| **KPI-3** Confusión en pares de color (cada dirección) | < 10 % | 3 % · 0 % · **13 %** · 3 % | ❌ | 5 % · 11 % · 50 % · 32 % ❌ |
| **KPI-4** Automatización: % de fotos resueltas solas con ≥ 95 % de precisión | ≥ 50 % | 100 % (precisión 96,1 %) | ✅ | 29,4 % (precisión 97,0 %) ❌ |
| **KPI-5** Brecha train − validación | < 10 pp | 0,7 pp | ✅ | 13,3 pp ❌ |
| **KPI-6** Latencia por imagen en CPU | < 100 ms | 12,3 ms | ✅ | 2,0 ms ✅ |

KPI-3 se lee en el orden Bombay→Newfoundland · Newfoundland→Bombay · Samoyed→Great Pyrenees · Great Pyrenees→Samoyed.

**El modelo final cumple 5 de 6 KPIs.** El que falla es que el 13 % de los Samoyed de test (5 de 38) se predicen como Great Pyrenees.

## 4. Fuentes de datos

- **The Oxford-IIIT Pet Dataset**, del Visual Geometry Group de la Universidad de Oxford (Parkhi et al., 2012). Tiene 37 razas (12 de gatos y 25 de perros) y ~200 fotos por raza. Licencia CC BY-SA 4.0.
  - Oficial: https://www.robots.ox.ac.uk/~vgg/data/pets/
  - Kaggle: https://www.kaggle.com/datasets/tanlikesmath/the-oxfordiiit-pet-dataset
- Las **1.140 imágenes usadas** vienen incluidas en `data/images/` sin modificar. Si faltan, el notebook las descarga del sitio oficial.
- **Pesos preentrenados de ResNet18 (ImageNet-1K)**, de `torchvision`. Se descargan automáticamente la primera vez (~45 MB).

### Variante propia del grupo

| Criterio de la pauta | Cómo lo aplicamos |
|---|---|
| Selección específica de clases | 6 de 37 razas, en **pares de color** |
| Comparación entre clases visualmente similares | Par negro: `Bombay` (gato) vs `newfoundland` (perro). Par blanco: `samoyed` vs `great_pyrenees` |
| Clases de control | `Russian_Blue` (gato gris) y `Sphynx` (gato sin pelo) |
| Semilla propia | `SEED = 1102` para la partición y los entrenamientos (la ablación usa además 1103 y 1104) |
| Reducción controlada del dataset | 190 fotos por raza (las primeras 190 en orden alfabético de archivo). 1.140 en total, balanceado |
| Distintas estrategias de preprocesamiento | 64 px sin aumento, 64 px con data augmentation y 160 px para transfer learning |

**Por qué estos pares:** en la EP1 el MLP confundía al gato negro con el perro negro. Si un modelo solo mira el color, no puede separar ninguno de los dos pares. Si mira forma, debería separar el par negro (gato vs perro, anatomías muy distintas). El par blanco es el desafío difícil: son dos perros grandes, blancos y parecidos.

## 5. Preparación y análisis exploratorio (EDA)

### 5.1 Lo que encontramos

**Tamaños variados.** La mediana es de 500×375 px, el mínimo de 103 px y casi ninguna foto es cuadrada. Hay que redimensionar a un tamaño fijo.

![Tamaños](images/eda_tamanos.png)

**Calidad de los archivos.** Las 1.140 imágenes están en RGB y ninguna está corrupta.

**Las fotos son reales y variadas:** distintos fondos, posturas, iluminación, y a veces personas en la imagen.

![Muestras](images/eda_muestras.png)

**El color no alcanza.** El brillo medio de los pares se superpone: Bombay 0,40 vs Newfoundland 0,45, y Samoyed 0,45 vs Great Pyrenees 0,43. Para medirlo entrenamos un modelo de **"solo color"**: una regresión logística sobre un histograma RGB de 24 valores, sin ninguna información de forma.
- Llega a **34,2 %** en validación, el doble del azar (16,7 %).
- Pero confunde mucho dentro de cada par: 32 % de los Newfoundland se van a Bombay y 24 % de los Samoyed a Great Pyrenees.

Este es el piso que cualquier red debe superar.

![Brillo](images/eda_brillo_por_clase.png)

### 5.2 Partición

Es estratificada 60/20/20 con `random_state = 1102`, idéntica a EP1 y EP2.

| Conjunto | Fotos | Por raza | Uso |
|---|:---:|:---:|---|
| Train | 684 | 114 | Ajustar pesos |
| Validación | 228 | 38 | Comparar configuraciones, elegir hiperparámetros, early stopping y umbral |
| Test | 228 | 38 | **Solo** para el reporte final. No se usó en ninguna decisión |

La partición exacta (qué archivo quedó en qué conjunto) está en `data/splits.csv`. El notebook verifica que no haya fotos repetidas entre conjuntos.

### 5.3 Transformaciones

| Estrategia | Modelos | Pasos |
|---|---|---|
| Sin aumento, 64 px | MLP, CNN base; val/test de las CNN | resize 64×64 → escala [0,1] → normalización (media/desv. de ImageNet) |
| Data augmentation, 64 px | CNN con augmentation (solo train) | espejo horizontal (p = 0,5), rotación ±15°, brillo/contraste/saturación ±20 % |
| Transfer learning, 160 px | ResNet18 | train: recorte aleatorio de 160 desde 176 + espejo + jitter. Val/test: recorte central de 160 |

El aumento **solo se aplica en train**, para medir siempre sobre la foto real.

![Augmentation](images/prep_augmentation.png)

## 6. Metodología: CRISP-DM

| Fase | Qué hicimos | Dónde está |
|---|---|---|
| 1. Comprensión del negocio | Problema del refugio, objetivos y KPIs medibles definidos antes de entrenar | §1–3 de este informe · §1 del notebook |
| 2. Comprensión de los datos | EDA: tamaños, calidad, muestras, análisis de color y línea base de "solo color" | §5.1 · notebook §3 |
| 3. Preparación de los datos | Selección de la variante, partición estratificada trazable y tres estrategias de preprocesamiento | §5.2–5.3 · notebook §4 |
| 4. Modelado | MLP base → CNN base → ablación de 5 técnicas × 3 semillas → búsqueda de hiperparámetros → CNN mejorada → ResNet18 | §7–8 · notebook §5 |
| 5. Evaluación | Métricas en test, matrices de confusión, pares de color, análisis de errores, Grad-CAM, umbral y KPIs | §9 · notebook §6 |
| 6. Despliegue | Función `predecir_raza()` y script `predict.py` con decisión automática o de revisión humana | §10 · notebook §7 |

**Reglas que seguimos en todo el proyecto:**
- Una sola función de entrenamiento para todos los modelos, para que las diferencias vengan del modelo y no del código.
- Toda decisión se toma en validación.
- Test se abre una vez, al final.
- Cada entrenamiento queda registrado (27 en total, en `models/registro_experimentos.csv`).

## 7. Desarrollo de los modelos

Configuración común: optimizador **AdamW**, scheduler **Cosine Annealing**, pérdida **CrossEntropy**, batch de 32, máximo 35 épocas, CPU.

### A · MLP base (enfoque de la EP1)
- Arquitectura: `Flatten (12.288) → 512 → 256 → 6`, con ReLU y Dropout 0,3. **6.424.838 parámetros**.
- Lo **reentrenamos** con el mismo pipeline, en vez de copiar el número de la EP1, para que la comparación sea justa.
- Resultado: 52,6 % en test, con una brecha de 46,9 pp. Memoriza train (99 %) y su pérdida de validación **sube** desde la época 3.

### B · CNN base (sin regularización)
Es la arquitectura de 4 bloques de la EP2, sin dropout, sin augmentation, sin weight decay y sin early stopping.

```
Bloque k: Conv 3×3 (padding 1) → BatchNorm → ReLU → MaxPool 2×2
Filtros:  3 → 32 → 64 → 128 → 256        Resolución: 64 → 32 → 16 → 8 → 2 (AdaptiveAvgPool)
Cabeza:   Flatten(1.024) → [Dropout p1] → Linear(128) → BatchNorm → ReLU → [Dropout p2] → Linear(6)
```

- Tiene **521.606 parámetros**, 12,3 veces menos que el MLP. La convolución reutiliza el mismo filtro de 3×3 en toda la imagen en vez de conectar cada píxel con cada neurona.
- Resultado: train llega a 100 % y validación se queda en ~70 %. Es un sobreajuste claro.

![Modelos base](images/curvas_modelos_base.png)

### C · CNN mejorada
Es la misma arquitectura con toda la regularización (dropout 0,4/0,3, augmentation, weight decay 0,05 y early stopping con paciencia 8) y los mejores hiperparámetros de la búsqueda (§8.2): **lr = 2e-3**. Su mejor época fue la 34.

### D · Transfer learning con ResNet18
Parte de una ResNet18 preentrenada en ImageNet, a la que se le cambia la última capa por una de 6 salidas. Tiene 11,18 M de parámetros.
1. **Fase 1, extracción de características (3 épocas):** la red está congelada y solo se entrena la capa final, con lr 1e-3. Llega a 92,1 % en validación.
2. **Fase 2, fine-tuning:** se descongela todo, con lr 2e-4 en el backbone y 1e-3 en la cabeza, augmentation, weight decay 0,05 y early stopping (paciencia 4). Cortó en la época 5, con la mejor en la 1. Llega a 98,2 % en validación.

> **Limitación que hay que declarar:** ImageNet incluye *Samoyed*, *Great Pyrenees* y *Newfoundland* entre sus 1.000 clases. Parte de la ventaja de la ResNet viene de ese conocimiento previo. Es el uso legítimo del transfer learning, pero la comparación con las redes entrenadas desde cero no es "en igualdad de condiciones".

## 8. Optimización de hiperparámetros y técnicas de regularización

### 8.1 Ablación: ¿qué técnica fue más efectiva?

Partimos de la CNN base y agregamos **una técnica a la vez**. Cada configuración se entrenó con 3 semillas (1102, 1103 y 1104) y se midió en validación.

| Config | Val acc (media ± desv.) | Mejora vs base | Brecha train−val |
|---|:---:|:---:|:---:|
| base | 71,9 % ± 3,8 | – | 28,1 pp |
| + dropout (0,4 / 0,3) | 76,5 % ± 0,9 | +4,5 pp | 23,5 pp |
| **+ data augmentation** | **78,4 % ± 2,5** | **+6,4 pp** | 21,3 pp |
| + weight decay 0,05 | 74,0 % ± 2,2 | +2,0 pp | 26,0 pp |
| + early stopping (paciencia 8) | 72,4 % ± 3,9 | +0,4 pp | 27,6 pp |
| completa (todas) | 74,9 % ± 2,0 | +2,9 pp | **19,2 pp** |

![Ablación](images/ablacion_regularizacion.png)

**Interpretación:**
- **Data augmentation fue la técnica más efectiva.** El problema de fondo es que hay pocas fotos (114 por raza) y la red las memoriza. Con augmentation, la red ve en cada época versiones distintas de cada foto y tiene que aprender rasgos que sobreviven al espejo, la rotación y los cambios de luz.
- **Dropout** fue la segunda, y la más estable entre semillas (± 0,9).
- **Weight decay** aportó poco. Con BatchNorm en cada capa, achicar los pesos cambia poco lo que la red calcula.
- **Early stopping** no subió la accuracy, porque con Cosine Annealing la pérdida de validación de la base se estanca en vez de subir. Su aporte fue de **tiempo**: entrenó ~18 % menos (corte entre las épocas 26 y 32).
- **La combinación completa** tiene la menor brecha, pero menos accuracy que augmentation sola. Con todo junto la red aprende más lento: su mejor época queda entre la 30 y la 35, o sea, todavía estaba mejorando. Eso nos llevó a buscar un learning rate mayor.

### 8.2 Búsqueda de hiperparámetros (grilla sobre la configuración completa)

| | lr = 3e-4 | lr = 7e-4 | **lr = 2e-3** |
|---|:---:|:---:|:---:|
| **dropout p1 = 0,4** | 75,0 % | 76,8 % | **79,8 %** |
| dropout p1 = 0,6 | 69,7 % | 73,2 % | 72,4 % |

![HP](images/busqueda_hiperparametros.png)

- Un **lr mayor** ayuda a la red regularizada a converger en 35 épocas.
- **Dropout 0,6** es demasiado para una cabeza de 128 neuronas: fue peor con los tres learning rates.
- **Cuidado con el sesgo:** se usó una sola semilla y se eligió el máximo de 6 valores ruidosos, así que el 79,8 % de validación es optimista. Por eso el test (76,3 %) queda algo por debajo.

![CNN base vs mejorada](images/curvas_cnn_base_vs_mejorada.png)

## 9. Evaluación de resultados

### 9.1 Comparación en test (228 fotos nunca vistas)

El modelo final se eligió **antes de abrir test**, por accuracy de validación entre C (79,8 %) y D (98,2 %).

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | F1 peor raza | Brecha | Entrenamiento | Latencia |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| A · MLP base | 52,6 % | 0,527 | 0,526 | 0,522 | 0,377 | 46,9 pp | 19 s | 0,8 ms |
| B · CNN base | 77,2 % | 0,772 | 0,772 | 0,770 | 0,658 | 30,3 pp | 79 s | 2,6 ms |
| C · CNN mejorada | 76,3 % | 0,768 | 0,763 | 0,763 | 0,522 | 13,3 pp | 90 s | 2,0 ms |
| **D · ResNet18** | **96,1 %** | **0,962** | **0,961** | **0,960** | **0,917** | **0,7 pp** | 134 s | 12,3 ms |

Referencias: azar 16,7 % · solo color 34,2 % (validación).

![Comparación](images/comparacion_modelos_test.png)

**Lectura crítica:**
- **MLP → CNN:** +24,6 pp con 12 veces menos parámetros. Es el salto más grande entre los modelos entrenados desde cero.
- **CNN base vs CNN mejorada: en test empatan.** Hay 2 fotos de diferencia (77,2 % vs 76,3 %) y el error estándar de un test de 228 fotos es ~2,8 pp. Sería deshonesto decir que el modelo mejorado "ganó" en test. La regularización sí mejoró tres cosas que importan:
  - la **brecha** (30,3 → 13,3 pp);
  - la **pérdida de validación** (0,83 → 0,60), o sea, predicciones mejor calibradas;
  - la **accuracy de validación promedio en 3 semillas** (ablación).

  La CNN base de la semilla 1102 tuvo un test "afortunado" respecto de su validación (69,7 %).
- **La ResNet18 domina** en todas las métricas de calidad. A cambio es 21 veces más grande que la CNN y 6 veces más lenta, aunque 12 ms por foto sigue siendo despreciable para un refugio.

### 9.2 Matrices de confusión

![Matrices](images/matrices_confusion_test.png)

Reporte por raza del modelo final:

| Raza | Precision | Recall | F1 |
|---|:---:|:---:|:---:|
| Bombay | 0,974 | 0,974 | 0,974 |
| Russian_Blue | 1,000 | 0,974 | 0,987 |
| Sphynx | 0,974 | 0,974 | 0,974 |
| great_pyrenees | 0,881 | 0,974 | 0,925 |
| newfoundland | 0,974 | 1,000 | 0,987 |
| samoyed | 0,971 | 0,868 | 0,917 |

### 9.3 ¿Forma o color? Los pares de color

| Confusión (test) | MLP | CNN base | CNN mejorada | ResNet18 |
|---|:---:|:---:|:---:|:---:|
| Bombay → Newfoundland | 21 % | 5 % | 5 % | 3 % |
| Newfoundland → Bombay | 26 % | 11 % | 11 % | 0 % |
| Samoyed → Great Pyrenees | 29 % | 24 % | **50 %** | 13 % |
| Great Pyrenees → Samoyed | 47 % | 26 % | 32 % | 3 % |

![Pares](images/confusion_pares_color.png)

- **Par negro, hipótesis confirmada.** Desde la CNN, el gato negro y el perro negro casi no se confunden. Al conservar la estructura 2D, la red separa un gato de un perro aunque tengan el mismo color.
- **Par blanco, no resuelto por las CNN propias.** A 64×64 dos perros blancos grandes se reducen a una mancha blanca, y lo que los distingue (orejas, hocico, textura del pelo) casi no se ve. La CNN mejorada incluso empeora en Samoyed. Solo la ResNet18 a 160 px, con rasgos aprendidos en millones de fotos, lo baja a 13 % / 3 %.

### 9.4 Análisis de errores

**ResNet18: 9 errores de 228.**
- 6 son del par blanco: 5 samoyed→great_pyrenees y 1 al revés.
- 3 son casos raros: un Russian Blue con luz rojiza que parece Sphynx, un Sphynx oscuro que se va a Bombay y un Bombay detrás de una reja.
- 6 de los 9 errores tienen confianza bajo 80 %, pero 2 tienen más de 95 %. **Un umbral de confianza no ataja todos los errores.**

![Errores](images/errores_modelo_final.png)

**CNN mejorada: 54 errores.** 31 son del par blanco y 6 del par negro.

### 9.5 Grad-CAM: ¿qué mira la red?

![Grad-CAM CNN](images/gradcam_cnn_mejorada.png)
![Grad-CAM ResNet](images/gradcam_resnet18.png)

- **CNN mejorada:** en varios aciertos el mapa de calor está en el **fondo**: el telón verde del Russian Blue, el sillón del Great Pyrenees, el pasto alrededor del Samoyed. La red aprendió en parte el contexto típico de cada raza. **Esto corrige la EP2**, donde afirmamos que la CNN "no mira el fondo". La evidencia no lo sostiene.
- **ResNet18:** el calor cae de forma consistente sobre la cara y el cuerpo del animal, también en los errores. Sus errores vienen de fotos realmente ambiguas, no de mirar el lugar equivocado.
- A esta resolución (mapas de 8×8 y 5×5), Grad-CAM marca regiones y no detalles como "la oreja". Lo usamos como revisión cualitativa, no como prueba.

### 9.6 Umbral de revisión humana (KPI-4)

El umbral se eligió en validación: es la confianza mínima con la que las fotos aceptadas mantienen ≥ 95 % de precisión.
- **ResNet18:** cualquier umbral desde 0,40 cumple, así que acepta el 100 % de las fotos de test con 96,1 % de precisión.
- **CNN mejorada:** necesita 0,94, y solo automatiza el 29,4 % de las fotos.

![Umbral](images/umbral_revision_humana.png)

## 10. Prototipo (despliegue)

**En el notebook (§7):** `predecir_raza(ruta)` devuelve un diccionario con la raza, la confianza, el top-3 y la decisión.

**Desde la terminal** (salida real, con dos fotos de test):

```
$ python predict.py data/images/samoyed_103.jpg data/images/Bombay_100.jpg
Modelo: D · ResNet18 transfer | umbral de revisión humana: 0.40
data/images/samoyed_103.jpg: samoyed (100%) -> ficha automática  [top-3: samoyed 100%, great_pyrenees 0%, Russian_Blue 0%]
data/images/Bombay_100.jpg: Bombay (100%) -> ficha automática  [top-3: Bombay 100%, Sphynx 0%, newfoundland 0%]
```

`predict.py` lee `models/config_modelo_final.json` (modelo, preprocesamiento, clases y umbral) y los pesos de `models/resnet18_transfer.pt`. Funciona con cualquier imagen JPG o PNG.

![Prototipo](images/prototipo_predicciones.png)

## 11. Conclusiones, limitaciones y recomendaciones

### Conclusiones
1. **Para imágenes, la arquitectura importa más que la cantidad de parámetros.** La CNN, con 12 veces menos parámetros, supera al MLP por 24,6 pp y casi elimina la confusión del par negro. Eso responde la pregunta de la EP1: la CNN sí aprende forma.
2. **Data augmentation es la técnica de regularización más efectiva** en nuestro problema (+6,4 pp en promedio de 3 semillas). Le siguen dropout (+4,5 pp) y weight decay (+2,0 pp). Early stopping ahorra tiempo pero no mejora la accuracy.
3. **La regularización mejoró la generalización de la CNN, pero no su accuracy en test**, y no resolvió el par blanco. El límite está en la resolución (64 px) y en la cantidad de datos (684 fotos), no en la regularización.
4. **Transfer learning es la mejor solución cuando hay pocas fotos.** La ResNet18 llega a 96,1 %, cumple 5 de 6 KPIs y corre en 12 ms por foto en CPU. Es el modelo que proponemos llevar al refugio.

### Limitaciones
- **Test pequeño:** 228 fotos (38 por raza). Cada foto mueve 0,44 pp, así que diferencias menores a ~3 pp no son concluyentes.
- **Conocimiento previo de ImageNet:** 3 de nuestras razas ya están en ImageNet. En razas que no estén en ImageNet el rendimiento probablemente sería menor.
- **Solo 6 razas:** el sistema no sabe decir "esta raza no la conozco". Un quiltro o una raza fuera de la lista recibirá igual una de las 6 etiquetas.
- **Fotos del dataset:** son fotos "lindas" de internet. Las fotos reales de un refugio (jaulas, mala luz, celular) pueden rendir peor. Uno de nuestros errores es justamente un gato detrás de una reja.
- **Una semilla** en la búsqueda de hiperparámetros y en los modelos finales. Solo la ablación usa 3.
- **Reproducibilidad:** en otro computador o con otra versión de PyTorch los números pueden variar ±1–2 pp.

### Recomendaciones para el refugio
1. **Usar el sistema como pre-llenado, no como decisión final.** Un umbral conservador (~0,85) todavía automatiza cerca del 95 % de las fichas y deja el resto a una persona.
2. **Revisar por muestreo** las fichas automáticas, porque el modelo puede equivocarse con confianza alta.
3. **Tratar con cuidado al par Samoyed / Great Pyrenees.** Si el modelo duda entre ambos, mostrar las dos opciones al voluntario.
4. **Juntar fotos propias del refugio** para reentrenar. Es la mejora más barata y la que más se acerca al uso real.

### Qué haríamos con más tiempo o recursos
- Agregar una clase **"otra / no sé"**, o un detector de fotos fuera de distribución.
- Probar la CNN propia a **128 px** y con más épocas, porque la versión regularizada todavía estaba mejorando en la época 35.
- Fine-tuning de redes más modernas (EfficientNet, ConvNeXt) y validación cruzada para tener intervalos de confianza.
- Evaluar con fotos reales de un refugio chileno.

---

## Estructura del proyecto

```
eft_clasificador_mascotas/
├── README.md                     ← este informe técnico
├── requirements.txt
├── predict.py                    ← prototipo por línea de comandos
├── data/
│   ├── README.md                 ← origen, licencia y criterio de selección
│   ├── images/                   ← 1.140 imágenes de la variante
│   └── splits.csv                ← partición train/val/test (trazabilidad)
├── notebooks/
│   └── EFT_clasificador_mascotas.ipynb   ← desarrollo completo, ejecutado
├── models/
│   ├── resnet18_transfer.pt      ← modelo final
│   ├── cnn_mejorada.pt · cnn_base.pt
│   ├── config_modelo_final.json  ← preprocesamiento, clases y umbral del prototipo
│   ├── resultados_eft.json       ← todas las métricas reportadas
│   ├── comparacion_test.csv · ablacion_regularizacion.csv · busqueda_hiperparametros.csv
│   └── registro_experimentos.csv ← los 27 entrenamientos
└── images/                       ← todas las figuras del informe
```

## Cómo ejecutar

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook EFT_clasificador_mascotas.ipynb     # Run All
```

- **Ejecución completa:** ~36 minutos de entrenamiento en CPU (2 núcleos). Una GPU se detecta y se usa sola.
- **Revisión rápida:** `EFT_MODO_RAPIDO=1 jupyter notebook ...` usa 1 semilla y 12 épocas, y corre en ~8 minutos. Las cifras de este informe son de la ejecución completa.
- La primera vez se descargan los pesos de ResNet18 (~45 MB). No hace falta ninguna ruta absoluta.

**Entorno usado:** Python 3.13 · PyTorch 2.15 · torchvision 0.29 · scikit-learn 1.9.

---

## Anexo A · Trazabilidad

### A.1 Parámetros que definen el resultado

| Elemento | Valor |
|---|---|
| Semilla | `1102` (partición, modelos finales y HP). Ablación: 1102, 1103 y 1104 |
| Clases | Bombay, Russian_Blue, Sphynx, great_pyrenees, newfoundland, samoyed |
| Selección | Primeras 190 por raza en orden alfabético de archivo |
| Partición | Estratificada: 20 % test, y del resto 25 % val → 684 / 228 / 228 (`data/splits.csv`) |
| Normalización | mean [0,485; 0,456; 0,406] · std [0,229; 0,224; 0,225] |
| Augmentation (64 px) | flip 0,5 · rotación ±15° · ColorJitter 0,2/0,2/0,2 |
| Augmentation (160 px) | RandomResizedCrop 160 (escala 0,7–1,0) desde 176 · flip · jitter 0,2 |
| MLP | 12.288-512-256-6 · dropout 0,3 · AdamW lr 3e-4 · 35 épocas |
| CNN base | 4 bloques · sin regularización · AdamW lr 7e-4 · 35 épocas |
| CNN mejorada | dropout 0,4/0,3 · aug · wd 0,05 · ES paciencia 8 · **lr 2e-3** · mejor época 34 |
| ResNet18 | ImageNet · fase 1: solo fc, lr 1e-3, 3 épocas · fase 2: todo, lr 2e-4/1e-3, wd 0,05, ES paciencia 4 |
| Común | AdamW · CosineAnnealing (eta_min = 1 % del lr) · CrossEntropy · batch 32 |
| Umbral de revisión | 0,40 (elegido en validación, precisión ≥ 95 %) |

### A.2 Registro de decisiones y cambios respecto de la EP2

| # | Qué había en la EP2 | Qué cambiamos en el EFT | Por qué |
|---|---|---|---|
| 1 | Rutas absolutas del computador de un integrante (`C:\Users\...`) | Rutas relativas + descarga automática + imágenes incluidas | Que cualquiera pueda ejecutarlo sin modificar nada |
| 2 | Métricas del MLP copiadas a mano desde la EP1 | El MLP se reentrena en el mismo notebook | Comparación justa y reproducible |
| 3 | `weight_decay = 1e-3` en AdamW | `0,05` | En AdamW el decaimiento se multiplica por el lr (7e-4 × 1e-3 ≈ 7·10⁻⁷ por paso): en la práctica no regularizaba |
| 4 | Brecha train−val de 8,5 pp, con train medido sobre fotos aumentadas | Train medido **sin aumento** → 13,3 pp en la CNN mejorada | La foto aumentada es más difícil, así que la brecha antigua salía artificialmente baja |
| 5 | KPI de confusión Bombay/Newfoundland reportado como 5,2 % | Medido por dirección desde la matriz: 5 % y 11 % | La cifra de la EP2 no calzaba con su propia matriz de confusión |
| 6 | "Grad-CAM demuestra que la red no mira el fondo" | Se muestran aciertos y errores, y se reporta que la CNN sí usa el fondo en parte | La afirmación no se sostenía con la evidencia |
| 7 | La presentación y el notebook de la EP2 tenían cifras distintas | Una sola fuente: `models/resultados_eft.json` | Que informe, notebook y presentación digan lo mismo |
| 8 | Todas las técnicas aplicadas juntas, una semilla | Ablación técnica por técnica con 3 semillas | Para poder responder qué técnica fue más efectiva |
| 9 | Checkpoint por mejor accuracy de validación | Early stopping por pérdida de validación, con restauración de pesos | Criterio explícito y medible en la ablación |
| 10 | Un solo enfoque mejorado | Se agrega transfer learning (ResNet18) | La EP2 lo dejó como "próximo paso" y el par blanco lo necesitaba |

### A.3 Pruebas realizadas

- **27 entrenamientos** registrados en `models/registro_experimentos.csv`: MLP, CNN base, 18 de ablación, 5 nuevos de la grilla y las 2 fases de la ResNet. La fila "CNN base" y "Ablación · base · seed 1102" son el mismo entrenamiento.
- **Corrida de prueba en modo rápido** (12 épocas) antes de la corrida completa, para validar que el notebook corre de principio a fin.
  - En esa corrida corta la regularización parecía empeorar los resultados. Con 35 épocas se vio que solo aprendía más lento.
  - Por eso fijamos 35 épocas para el informe.
- **Verificación de no-fuga:** `assert` sin intersección entre train, val y test.

---

## Anexo B · Respuestas cortas a las preguntas orientadoras

| Pregunta | Respuesta | Evidencia |
|---|---|---|
| ¿Por qué ese dataset? | Fotos reales y variadas, razas visualmente parecidas, tamaño manejable en CPU, y continuidad con EP1/EP2 para medir el progreso | §4 |
| ¿Qué variante definieron? | 6 razas en pares de color, semilla 1102, 190 fotos por raza | §4 |
| ¿Qué preprocesamiento y por qué? | Resize a tamaño fijo porque las fotos varían. Normalización de ImageNet. Augmentation solo en train, contra el sobreajuste. 160 px para la ResNet | §5.3 |
| ¿Diferencias entre base y mejorado? | MLP→CNN: +24,6 pp. CNN base→mejorada: misma accuracy en test, pero brecha 30→13 pp. CNN→ResNet: +19,8 pp | §9.1 |
| ¿Qué evidencia de generalización? | Test intacto hasta el final, brecha de 0,7 pp, val ≈ test (98,2 % vs 96,1 %) y 3 semillas en la ablación | §8.1, §9.1 |
| ¿Qué errores y cómo se interpretan? | El par blanco concentra los errores: falta resolución y datos. Hay casos ambiguos (luz rojiza, reja) y 2 errores con confianza > 95 % | §9.4 |
| ¿Qué regularización fue más efectiva? | Data augmentation (+6,4 pp), luego dropout (+4,5 pp) | §8.1 |
| ¿Qué cambiarían con más recursos? | Clase "otra", CNN a 128 px con más épocas, fotos reales de refugio y validación cruzada | §11 |
