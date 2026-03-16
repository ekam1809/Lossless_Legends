# User study: virtual try-on realism and temporal stability

## Purpose

Assess perceived realism and temporal stability of the virtual try-on system via a small-scale user evaluation, as specified in the project proposal.

## Baselines

Compare the **full system** (Kalman smoothing + TPS warp + perceptual lighting) against:

1. **Baseline A – No smoothing:** Same pipeline with Kalman filtering disabled (raw MediaPipe landmarks used for warp). This isolates the effect of temporal smoothing on jitter/flicker.
2. **Baseline B – No lighting:** Same pipeline with the lighting adaptation module disabled (garment brightness unchanged). This isolates the effect of perceptual lighting on realism.

Optionally, a **naïve overlay** (e.g. affine-only warp, no smoothing, no lighting) can be included as a third baseline.

## Protocol

- **Participants:** 5–10 participants (course project scale).
- **Stimuli:** 2–3 short video clips (e.g. 10–15 seconds each) per condition:
  - Full system
  - Baseline A (no smoothing)
  - Baseline B (no lighting)
- **Task:** Participants watch each clip and rate on a Likert scale (e.g. 1–5):
  - **Realism:** “The virtual garment looks like it belongs in the scene.” (1 = strongly disagree, 5 = strongly agree)
  - **Temporal stability:** “The garment movement was smooth and stable (no distracting jitter or flicker).” (1 = strongly disagree, 5 = strongly agree)
- **Design:** Present clips in random order; do not reveal which condition is which until after ratings (if possible). Record ratings per clip per participant.
- **Analysis:** Report mean (and std) per condition for each question; brief comparison (e.g. full system vs each baseline).

## Ethics and consent

- **Consent:** Participants must be informed that the study involves viewing short video clips of a virtual try-on system and answering short questionnaires. They may withdraw at any time. Obtain verbal or written consent before the session.
- **Privacy:** Do not store identifiable images or video of participants unless they explicitly consent. Pre-recorded clips of the system (without showing participants’ faces if they object) are preferred over live recording of participants for the stimuli.
- **Data:** Store only anonymized ratings (e.g. condition ID, ratings, no names). Retain data only as needed for the course report; delete or anonymize after the project.
- **Course compliance:** Follow your institution’s guidelines for human subject research; for many course projects, a simple consent and minimal data handling suffice.

This ethics note should be included in the project report (e.g. in the “User study” or “Evaluation” section).
