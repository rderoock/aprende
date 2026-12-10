# Aprende Común

[English](README.md)

Aprende Común entrena un modelo de voz propio del grupo con grabaciones que el grupo guarda. Es la segunda herramienta de Común, después de [Sala Común](https://github.com/rderoock/comun).

Las grabaciones son las muestras de idioma de Sala: clips cortos con lo que se dijo, escrito como lo escribe la comunidad, guardados cifrados en la memoria del grupo. Cada persona da permiso aparte para probar y para entrenar, y la carta del grupo tiene que permitir entrenar.

La memoria se lleva en mano; no se sube a ningún lado. En una computadora con más capacidad (una de escritorio con GPU, en una organización de confianza), Aprende abre la memoria con la clave del grupo, lee las muestras en la memoria RAM, ajusta el modelo de voz Omnilingual de Meta, lo califica con muestras que no usó para entrenar, y escribe el modelo y un informe de vuelta en la memoria, cifrados. No escribe nada más en esa computadora, pero sí ve las muestras en su memoria mientras entrena, así que tiene que ser una de confianza. De vuelta en Sala, el grupo compara los resultados y decide si lo usa.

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

## Lo que se aparta

Una de cada cinco muestras, más o menos, nunca se usa para entrenar; se elige por su id, así que sigue apartada cuando el grupo agrega más. Los resultados de antes y después salen de esas muestras: son honestos, pero pocos. Con 20 muestras, dependen de cuatro.

## Estado

Prototipo. Las pruebas entrenan un modelo pequeño de prueba en cada cambio. Primera prueba con el modelo real (diciembre de 2026), mixteco del oeste de Juxtlahuaca, 40 clips del corpus público de Meta: 22 minutos sin GPU, y las letras con error en los 8 clips apartados bajaron de 35% a 19%. El modelo base ya había visto ese corpus, así que esto prueba que funciona, no cuánto ayudan las grabaciones de una comunidad. En Sala, la página de facilitación muestra los modelos de la memoria con sus resultados. Usar uno es un cambio de reglas que el grupo vota; luego Sala lo carga sobre el modelo de Meta en las reuniones en esa lengua.

AGPL-3.0-or-later (ver LICENSE).
