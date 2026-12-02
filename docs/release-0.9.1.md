# ParaNAM Trainer 0.9.1

## Smaller NAM and PNAM exports

- Exported `.nam` and `.pnam` files use compact decimal representations for float32 weights, including models nested in static and parametric containers.
- Loading the exported decimals recovers the original float32 weight bits. This reduces file size without quantizing the weights or changing the JSON model schema.
- In a benchmark with one million sampled float32 weights, compact JSON shrank from 20.64 MB to 11.91 MB (42.3%). Actual savings depend on the model and its weights.
- Float64 model weights, configuration, metadata, and higher precision values introduced by export hooks retain their precision.
- Added bitwise round-trip, file-size, nested-model, dtype, and export-hook regression checks to CI.
- The Model Editor also compacts long float32 weight decimals when using **Save** or **Save copy**, including imported NAM/PNAM files and nested models. Values with additional precision are preserved, as are metadata, configuration, and the original-file backup on overwrite.

Existing models remain compatible and are not rewritten automatically. To reduce an existing file, open it in the Model Editor and save it again, or use **Save copy** to keep the original file.
