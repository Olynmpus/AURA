# Day 06 noise-bank design and interpretation

## Scope

The first implementation creates a compact, listenable, traceable subset of
the 11 acquired DEMAND environments. It keeps all original recordings intact
and does not yet produce speech/noise mixtures.

## Microphone layout

Coordinates are copied from DEMAND's `arraypos.m`, with row order mapped to
`ch01.wav` through `ch16.wav` as established by `ich2wav.m` (`channels=1:16`).
The two microphones nearest the geometrical array centre are ch06 and ch11,
each approximately 25 mm from the centre and 50 mm apart. They are separate
mono sensors, not an ear pair.

## Segment selection

For each source recording, five 4-second excerpts are selected evenly between
10 seconds after the start and 10 seconds before the end. The source recording
is loaded once; excerpt values are written using the source WAV subtype. No
normalisation, filtering, resampling, spatial rendering or SNR scaling is
applied.

## Interpretation of source types

The environment IDs are retained as the authoritative source labels. Category
labels in the manifest are broad descriptive groupings only. Recordings can
contain multiple simultaneous environmental sources; the environment ID does
not guarantee a single noise class or the presence of intelligible talkers.

## Next validation stage

1. Listen to all 11 environments for ch06 and ch11.
2. Compare channel spectra and levels without equalising them.
3. Inspect the DEMAND microphone coordinate frame and the selected source
   channels' relationship to the array plane.
4. Validate mono-to-binaural HRIR convolution using D1 and H10.
5. Generate a small set of speech/noise mixtures at the requested nine SNRs.
6. Check achieved overall and per-ear SNR after spatial rendering.
7. Only then generate the full 25-condition spatial design.
