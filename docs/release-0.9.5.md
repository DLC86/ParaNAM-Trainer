# ParaNAM Trainer 0.9.5

## Capture integrity

- Capture now checks the raw return for exact copies of short audio fragments, including copies that cross callback boundaries or recur several buffers later. The check runs with or without a clean loopback.
- Isolated matches produce a warning so you can review the take. Capture rejects a recording when multiple copies share the same lag and fragment length and recur at matching audio callback edges. A delay effect may produce an exact echo in an otherwise quiet passage and can still be captured.
- Replicate ESR is calculated after audio integrity and timing checks. Takes rejected for timing and takes with clipping have no Replicate ESR score.

## Imported WAVs

- Aligned WAVs imported for static captures show Replicate ESR when the dry input has identical first and last nine-second sections. Editable projects also recover missing scores for compatible returns imported earlier.
