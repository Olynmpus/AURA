# AURA Speech Metrics Baseline

This folder contains the AURA Speech Metrics Baseline report, figures, and the row-level pilot data and audit record.

## Files
- `AURA_Speech_Metrics_Baseline_Report.docx` — full report with rationale, criteria, method, results, interpretation, limitations and references.
- `pilot_results.csv` — 432 row-level metric evaluations.
- `pilot_audit.json` — execution audit.
- `figures/` — plots used in the report.

## Accepted metric set
- Primary: STOI, ESTOI, ViSQOL VNSIM.
- Supplementary: wideband PESQ.
- Optional experimental display: ViSQOL exponential MOS (a transformation of VNSIM-related features, not an independently validated perceptual MOS).
- Diagnostic only: ViSQOL lattice MOS-LQO.

## Scope
This is a controlled SNR-sensitivity engineering pilot using nine LibriSpeech dev-clean-2 utterances from three speakers, white and pink noise, eight SNR levels and three replicates (432 evaluations). It does not validate hearing-aid processing or listener outcomes.
