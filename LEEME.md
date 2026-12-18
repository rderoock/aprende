# Aprende Común

[English](README.md)

Aprende Común ayuda a que las computadoras del propio grupo entiendan mejor su lengua. Con las grabaciones que las personas autorizan compartir, entrena un modelo de voz que oye mejor al grupo, y un complemento pequeño que le enseña al modelo de texto a traducir las palabras del grupo. El grupo vota si usa cada uno.

**Prototipo temprano.** Se ha probado con grabaciones públicas, todavía no con un grupo. Vean [qué se ha probado](#qué-se-ha-probado).

## Cómo funciona para un grupo

1. En [Sala Común](https://github.com/rderoock/comun), las personas graban muestras cortas de su lengua y escriben lo que se dijo, como lo escribe la comunidad. Cada persona decide si su muestra sirve solo para probar modelos o también para entrenarlos. La carta del grupo tiene que permitir entrenar.
2. Alguien lleva la memoria del grupo, que está cifrada, a una computadora con más capacidad en una organización de confianza.
3. Ahí, Aprende entrena un modelo con las muestras, lo califica con muestras que no usó para entrenar, y escribe el modelo y un informe de vuelta en la memoria, cifrados. No se sube nada y nada queda en esa computadora. Sí ve las muestras mientras entrena, y por eso tiene que ser una computadora de confianza ([SECURITY.md](SECURITY.md)).
4. De vuelta en Sala, el grupo mira las calificaciones y vota si usa el modelo nuevo.

## Qué significan las calificaciones

Más o menos una de cada cinco muestras se aparta y nunca se usa para entrenar, y todos los modelos que el grupo compara se califican con las mismas muestras apartadas. Con pocas muestras, una calificación depende de muy pocos clips: con 20 muestras, de cuatro. Las muestras apartadas pueden incluir voces con las que el modelo entrenó, así que la calificación dice qué tan bien oye a quienes grabaron, no cómo oiría a alguien nuevo.

El informe también cuenta cuántas de las palabras propias del grupo (nombres, lugares, términos) oyó bien el modelo, y lista las letras del alfabeto del grupo que el modelo base no puede escribir.

## Retirar una muestra

Cualquiera puede borrar su muestra en Sala en cualquier momento. Un modelo entrenado no puede olvidarla, así que Aprende marca cada modelo entrenado con una muestra que luego se borró o perdió el permiso. El grupo entrena otra vez sin ella, o vuelve al modelo de Meta.

## Complementos de traducción

Cuando la carta guarda traducciones, una muestra puede llevar su traducción al español o al inglés, y la persona hablante decide si ese par puede enseñarle al modelo de texto. Con 20 pares o más, Aprende puede entrenar un complemento pequeño. En Sala, las personas hablantes comparan las traducciones del modelo con y sin él, y el grupo solo puede proponer usarlo después de comparar al menos cinco frases. Unas cuantas docenas de frases enseñan las palabras y el modo de decir del grupo, no la lengua. La comparación es como el grupo descubre qué aprendió el complemento.

## Qué se ha probado

- **Modelo de voz.** Dos corridas en diciembre de 2026 con 40 clips de mixteco del oeste de Juxtlahuaca del corpus público de Meta, en una máquina pequeña en la nube sin GPU. Las letras equivocadas en los clips apartados bajaron de 35% a 19% en la primera corrida y de 66% a 17% en la segunda. El modelo de Meta ya había oído ese corpus, así que esto muestra que el proceso funciona, no cuánto ayudarían las grabaciones de un grupo. Calificaciones tan distintas con tan pocos clips son razón para esperar más muestras antes de confiar en un solo número.
- **Complemento de traducción.** Probado solo con un modelo diminuto de prueba. Todavía no se ha entrenado el modelo de texto real.
- Ningún grupo ha usado Aprende.

## Para quien hace el entrenamiento

Una vez, con internet (también baja el modelo base de Meta, así que entrenar no necesita red):

```
scripts/install.sh --gpu        # o sin --gpu: lento, pero funciona
```

Después, con la memoria del grupo conectada:

```
.venv/bin/python -m aprende check /media/drive/data
.venv/bin/python -m aprende train /media/drive/data --language jmx_Latn --hours 8
```

`check` muestra qué tiene la memoria, qué permite la carta y los modelos anteriores, incluidos los entrenados con muestras que luego se retiraron. `train` se niega si la carta no permite entrenar, si menos de 10 muestras tienen permiso para entrenar, o si la computadora puede pasar memoria al disco (corran antes `sudo swapoff -a`; zram está bien). El código de lengua es el mismo que usa Sala para la lengua del grupo. `--layers all` y `--base omniASR_CTC_1B` entrenan más del modelo y necesitan GPU.

Las grabaciones exportadas de Serambi (Enseña Común) van a la misma memoria con `scripts/serambi_drive.py <lengua> <memoria> <archivos exportados>`; los archivos también pueden ser un paquete de lengua, en carpeta o zip ([formato](https://github.com/rderoock/serambi/blob/main/docs/PACK-FORMAT.md)). Solo se copian las grabaciones cuyo hablante aceptó pruebas o entrenamiento, y solo las que tienen permiso de entrenamiento sirven para entrenar.

Para complementos de traducción:

```
scripts/install.sh --text       # una vez, con internet: el modelo de texto (unos 8 GB)
.venv/bin/python -m aprende text /media/drive/data --language jmx_Latn --into es
```

Una GPU de 12 GB o más es lo cómodo; una Mac con chip de Apple y bastante memoria debería funcionar; solo con el procesador tarda muchas horas. Las notas técnicas están en [CONTRIBUTING.md](CONTRIBUTING.md).

Aprende es una de las herramientas de [Común](https://rderoock.github.io/proyecto-comun/), con [Sala](https://github.com/rderoock/comun), [Morral](https://github.com/rderoock/morral) y Enseña ([Serambi](https://github.com/rderoock/serambi), un prototipo).

AGPL-3.0-or-later (ver LICENSE). Usa Omnilingual ASR y fairseq2 de Meta (Apache 2.0 y MIT) y PyTorch (BSD).
