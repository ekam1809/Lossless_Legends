# Scope and limitations

## Intended scope

- **Single user:** One person in frame; multi-person is not supported.
- **Frontal view:** Upper-body pose (shoulders, hips visible) works best; severe rotation may degrade warp quality.
- **Upper-body garment:** The pipeline is designed for shirts/tops; control points are shoulder- and hip-based.
- **Face visible for lighting:** The perceptual lighting module uses a face/cheek region to match garment brightness to the scene. If the face is not visible or detected, lighting fallback still runs (fixed or previous region).
- **CPU-only:** No GPU acceleration; target is real-time on a standard CPU (e.g. ≥15 FPS at 960×720).

## Limitations

- **Pose failure:** If pose detection fails (no person, occlusion, or fewer than 25 landmarks), the warp step returns the camera frame without a garment. Optionally, the pipeline can reuse the last valid smoothed landmarks for one frame to reduce flicker (see below).
- **Lighting:** Gamma is clamped to [0.5, 2.0]; very dark or very bright scenes may not be perfectly matched.
- **Warp model:** Current implementation uses a 4-point perspective transform (shoulders and hips). For full alignment with the written proposal, a Thin-Plate Spline (TPS) warp can be used instead; see the report for the control-point mapping.

## Pose-failure behavior

- **Default:** When `len(landmarks) < 25`, no garment is drawn for that frame (user sees only the camera feed).
- **Optional (flicker reduction):** The application can keep the last valid smoothed landmark set and use it for one frame when the current pose is invalid, so the shirt does not disappear briefly on momentary detection loss. This is configurable; when enabled, it is applied for at most one consecutive frame before requiring a new valid pose.
