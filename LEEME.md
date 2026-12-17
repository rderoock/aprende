# Aprende Común

[English](README.md)

Aprende Común entrena un modelo de voz propio del grupo con grabaciones que el grupo guarda, y un complemento de traducción para el modelo de texto con las traducciones que se graban junto a ellas. Es la segunda herramienta de Común, después de [Sala Común](https://github.com/rderoock/comun), para reuniones. La tercera es [Morral Común](https://github.com/rderoock/morral), un asistente sin internet en Tails. Una cuarta, Enseña Común, es un prototipo temprano: [Serambi](https://github.com/rderoock/serambi).

Las grabaciones son las muestras de idioma de Sala: clips cortos con lo que se dijo, escrito como lo escribe la comunidad, guardados cifrados en la memoria del grupo. Cada persona da permiso para que su muestra sirva para probar modelos, y puede dar otro para entrenar. La carta del grupo tiene que permitir entrenar.

Alguien lleva la memoria en mano a una computadora con más capacidad, como una de escritorio con GPU en una organización de confianza. Ahí Aprende abre la memoria con la clave del grupo, lee las muestras en la memoria RAM, ajusta el modelo de voz Omnilingual de Meta, lo califica con muestras que no usó para entrenar, y escribe el modelo y un informe de vuelta en la memoria, cifrados. No se sube nada y no escribe nada más en esa computadora, pero sí ve las muestras en su memoria mientras entrena, así que el grupo tiene que confiar en ella. De vuelta en Sala, el grupo compara los resultados y decide si lo usa.

## Uso

Una vez, con internet, en la computadora que entrena. Esto también descarga el modelo base de Meta, así que para entrenar no hace falta red:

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

Una de cada cinco muestras, más o menos, nunca se usa para entrenar. La mayoría se eligen por su id, y las que ya sirvieron para calificar un modelo anterior siguen apartadas, así que todos los modelos que el grupo compara se califican con las mismas muestras más las nuevas. Un modelo nunca se califica con lo que ya oyó al entrenar. Pero con 20 muestras, el resultado depende de cuatro. Sala no registra quién habla, así que entre las muestras apartadas puede haber voces con las que el modelo entrenó: el resultado mide qué tan bien oye a quienes grabaron, y no se sabe cómo oiría a alguien nuevo.

Además de las letras con error, el informe cuenta cuántas de las palabras del grupo (la lista de la carta: nombres, lugares, términos) el modelo oyó bien. Un modelo puede equivocarse en menos letras y aun así fallar en esas. El informe también lista las letras que el modelo base no puede escribir; se quitan del entrenamiento y cuentan como errores, para que el grupo vea qué pierde su alfabeto.

## Si alguien retira su muestra

Cualquier persona puede pedir que se borre su muestra en Sala. Un modelo entrenado no la puede olvidar, así que `check` señala cada modelo entrenado con una muestra que ya se borró o perdió el permiso. El grupo vuelve a entrenar sin ella y vota en Sala para cambiar de modelo, o regresa al de Meta.

## Complementos de traducción

La misma unidad también puede enseñarle la lengua del grupo al modelo de texto. Con la regla `translations` de la carta, una muestra lleva su traducción al español o al inglés, y quien habló decide si el par puede enseñar al modelo de texto. Entonces:

```
scripts/install.sh --text       # una vez, con internet: el modelo de texto (unos 8 GB) y el convertidor de llama.cpp
.venv/bin/python -m aprende text /media/unidad/data --language jmx_Latn --into es
```

`text` entrena un complemento (un LoRA, de unas decenas de megabytes) con los pares en las dos direcciones, con el mismo texto que envía el taller de Sala. Necesita al menos 20 pares y se niega si la carta no guarda traducciones o si la computadora usa swap en disco. Lo cómodo es una GPU de 12 GB o más; una Mac con Apple silicon y buena memoria debería servir, y con solo CPU tarda muchas horas. Cerca de un par de cada cinco se aparta (según un hash de su id, y todos los complementos siguientes lo respetan), y el complemento se convierte al archivo GGUF que carga el llama-server de Sala y se guarda cifrado en `addons/` en la unidad.

La calificación que imprime `text` es una medida aproximada de parecido de letras (chrF) en los pares apartados, con el modelo de tamaño completo. Sala usa una versión más pequeña, así que es solo una pista. En Sala, quienes hablan la lengua comparan las traducciones del modelo con y sin el complemento en esas mismas frases, y el grupo puede proponer usarlo solo después de cinco comparaciones. Si un par se borra o pierde su permiso después de entrenar, `check` y Sala marcan el complemento; no puede olvidar el par, así que se entrena otro sin él.

Unas decenas de frases enseñan las palabras y la forma de decir del grupo. No enseñan la lengua, y la comparación en Sala es la manera de saber qué aprendió. Las pruebas entrenan un modelo de juguete y convierten el resultado con el convertidor real de llama.cpp; un llama-server real confirma que el complemento está apagado por defecto y encendido en una sola petición. Todavía no se ha entrenado el modelo de 4B.

## Estado

Prototipo. Las pruebas entrenan un modelo pequeño de prueba en cada cambio. Primera prueba con el modelo real (diciembre de 2026), mixteco del oeste de Juxtlahuaca, 40 clips del corpus público de Meta: 22 minutos sin GPU, y las letras con error en los 8 clips apartados bajaron de 35% a 19%. Una segunda prueba, con otra división y sin red, bajó de 66% a 17% en 11 clips. Con tan pocos clips, los números varían mucho; conviene esperar más muestras antes de confiar en uno. El modelo base ya había oído ese corpus, así que esto solo muestra que el proceso funciona. Cuánto ayudan las grabaciones de una comunidad solo se puede medir con ellas. En Sala, la página de facilitación muestra los modelos de la memoria con sus resultados. Usar uno es un cambio de reglas que el grupo vota; luego Sala lo carga sobre el modelo de Meta en las reuniones en esa lengua.

AGPL-3.0-or-later (ver LICENSE).
