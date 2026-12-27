# Phase 2 methodology (provisional)

**Status:** Pipeline interfaces and safeguards are prepared. Dataset-specific transformations remain pending inspection of the five primary CSV files.

The planned workflow is independent file loading, source-schema inspection, explicit column mapping, timestamp diagnostics, duplicate review, and conservative integration. Exact timestamp matching is the default. Nearest-time alignment requires an explicit tolerance and preserves source timestamps, time differences, and stale flags. No unrestricted interpolation or forward fill is used.

Electrical processing is limited to verified telemetry fields. FFT/STFT/wavelet analysis and waveform claims require actual sufficiently sampled raw waveform records. Thermal processing distinguishes continuous temperatures from discrete indicator/alarm states. Numeric temperature derivatives are not calculated from indicators. Features use current and past observations only.

No experiment target or modality availability can be confirmed until the source files and documentation are inspected. No model training is included in this phase.
