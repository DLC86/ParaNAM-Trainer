# ParaNAM Trainer 0.9.4

## Fixed anchor + rotating chunks

- The fixed anchor is now part of model training for every bundled training input.
- Adjust **Fixed anchor duration** for bundled and Custom inputs. The default is 10 seconds. The app leaves at least one second of source audio for the rotating chunk.
- Bundled inputs keep their original first 10 seconds as the timing lead. The anchor starts at the beginning of the training region, chunks start after the anchor, and the original final 9 seconds remain reserved for Train ESR.
- Newly generated bundled and Custom Anchor + chunks signals have 400 milliseconds of silence between the training audio and the final nine-second Train ESR reference. The training range ends before this silence. Full length capture keeps its existing signal layout.
- Train ESR uses the preceding recorded samples as model context and scores the reserved tail. Existing Anchor + chunks recordings can be evaluated without adding silence to their WAVs or recapturing them.

Apply the plan again to use the new layout in an existing bundled Anchor + chunks project. Record the affected training takes against the new dry signals. Existing recordings remain on disk and frozen jobs retain their recorded audio.

## Capture timestamp notices

When clean loopback checks confirm audio integrity despite driver timestamp jumps, Capture keeps the notice in the capture list and displays the successful take in the usual cyan. Other quality warnings and recording failures still surface as before.
