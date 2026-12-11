# Aprende Común

[English](README.md)

Aprende Común entrena un modelo de voz propio del grupo con grabaciones que el grupo guarda. Es la segunda herramienta de Común, después de [Sala Común](https://github.com/rderoock/comun), para reuniones. La tercera es [Morral Común](https://github.com/rderoock/morral), un asistente sin internet en Tails.

Las grabaciones son las muestras de idioma de Sala: clips cortos con lo que se dijo, escrito como lo escribe la comunidad, guardados cifrados en la memoria del grupo. Cada persona da permiso aparte para probar y para entrenar, y la carta del grupo tiene que permitir entrenar.

Alguien lleva la memoria en mano a una computadora con más capacidad, como una de escritorio con GPU en una organización de confianza. Ahí Aprende abre la memoria con la clave del grupo, lee las muestras en la memoria RAM, ajusta el modelo de voz Omnilingual de Meta, lo califica con muestras que no usó para entrenar, y escribe el modelo y un informe de vuelta en la memoria, cifrados. No se sube nada y no escribe nada más en esa computadora, pero sí ve las muestras en su memoria mientras entrena, así que el grupo tiene que confiar en ella. De vuelta en Sala, el grupo compara los resultados y decide si lo usa.

## Uso

Una vez, con internet, en la computadora que entrena:

```
scripts/install.sh --gpu        # sin --gpu: lento, pero funciona
```

Luego, con la memoria conectada:

```
.venv/bin/python -m aprende check /media/memoria/data
.venv/bin/python -m aprende train /media/memoria/data --language jmx_Latn --hours 8
```

`check` muestra lo que hay, lo que permite la carta y los modelos anteriores. `train` no entrena si la carta no lo permite, si hay menos de 10 muestras con permiso, o si la computadora usa swap en disco (antes, `sudo swapoff -a`; zram no importa).

## Cómo se califica un modelo

Una de cada cinco muestras, más o menos, nunca se usa para entrenar. Se eligen por su id, así que son las mismas aunque el grupo agregue más. Los resultados de antes y después salen solo de ellas, así que un modelo nunca se califica con lo que ya oyó al entrenar. Pero con 20 muestras, el resultado depende de cuatro.

## Estado

Prototipo. Las pruebas entrenan un modelo pequeño de prueba en cada cambio. Primera prueba con el modelo real (diciembre de 2026), mixteco del oeste de Juxtlahuaca, 40 clips del corpus público de Meta: 22 minutos sin GPU, y las letras con error en los 8 clips apartados bajaron de 35% a 19%. El modelo base ya había oído ese corpus, así que esto solo muestra que el proceso funciona. Cuánto ayudan las grabaciones de una comunidad solo se puede medir con ellas. En Sala, la página de facilitación muestra los modelos de la memoria con sus resultados. Usar uno es un cambio de reglas que el grupo vota; luego Sala lo carga sobre el modelo de Meta en las reuniones en esa lengua.

AGPL-3.0-or-later (ver LICENSE).
