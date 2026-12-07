# Editing model graphs

## The row grammar

- every row is `[from, repeats, module, args]`
- `from` is an index, `-1`, or a list of indices to concatenate
- `module` is a name the registry resolves
- `args` are positional; keyword options go in a trailing dict

## Scale variants

- the `scales` block holds `[depth, width, max_channels]` per named size
- the trainer maps `--scale` onto the block; the graph stays one file
- `model_variants` in the YAML carries architecture choices per variant

## What the parser and builder do

- `animalposetracker.engine.nn.spec.parse` infers channel counts and spatial strides statically without importing PyTorch, so bad `from` indices and channel mismatches fail before any model is allocated
- validation works on machines without PyTorch installed
- unregistered module names are rejected outright
