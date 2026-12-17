# Contributing / Cómo contribuir

See / Ver [Sala's CONTRIBUTING.md](https://github.com/rderoock/comun/blob/main/CONTRIBUTING.md). Tests / Pruebas: `python -m pytest tests/`.

## Technical notes

- **Speech training** fine-tunes the top 8 layers of `omniASR_CTC_300M` by default, reading samples into memory only.
- **Held-out samples.** A hash of each sample's id picks about one in five, and any sample an earlier model was scored on stays held out, so every model is scored on the same samples plus new ones. Letters the base model's vocabulary lacks are left out of training and count as errors.
- **Translation add-ons** are LoRAs of a few tens of megabytes, trained on the pairs in both directions with the same prompt Sala's workshop sends, then converted to GGUF for llama-server and saved encrypted in `addons/` on the drive. Pairs are held out by hash the same way. The printed score is chrF on held-out pairs with the full-size model; Sala runs a smaller version, so it is only a hint.
- **Tests** train a tiny stand-in model on every change. For add-ons, they convert with llama.cpp's real converter and check with a real llama-server that the add-on is off by default and on for a single request. A manual job fine-tunes the real speech model on Meta's public corpus to check the pipeline end to end.

## Notas técnicas

- **El entrenamiento de voz** ajusta por omisión las 8 capas superiores de `omniASR_CTC_300M`, leyendo las muestras solo en memoria.
- **Muestras apartadas.** Un hash del id de cada muestra elige más o menos una de cada cinco, y toda muestra con la que se calificó un modelo anterior sigue apartada, así que cada modelo se califica con las mismas muestras más las nuevas. Las letras que el vocabulario del modelo base no tiene se dejan fuera del entrenamiento y cuentan como errores.
- **Los complementos de traducción** son LoRA de unas decenas de megabytes, entrenados con los pares en las dos direcciones y con el mismo prompt que manda el taller de Sala, convertidos a GGUF para llama-server y guardados cifrados en `addons/` en la memoria. Los pares se apartan por hash igual. La calificación que se imprime es chrF sobre pares apartados con el modelo de tamaño completo; Sala usa una versión más chica, así que solo es una pista.
- **Las pruebas** entrenan un modelo diminuto en cada cambio. Para los complementos, convierten con el convertidor real de llama.cpp y revisan con un llama-server real que el complemento esté apagado por omisión y prendido para una sola petición. Un trabajo manual ajusta el modelo de voz real con el corpus público de Meta para revisar todo el proceso.
