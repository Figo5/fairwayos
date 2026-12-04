# Cup publication from current pixels

The automatic video tracker uses a cup as an observed target. A flagstick or
optical-flow position cannot establish that target on its own. This gate applies
to the default tracker and every adaptive profile, including wider flag colors.
It introduces no user markers, per-clip coordinates, model downloads or runtime
LLM calls.

## Flag-supported cups

The current shaft foot needs a compact pale rim extending on both sides. The
rim must be at least four times the measured shaft width; a blurred pole end
cannot count as a rim. Its shape, proximity and turf surround must pass the
shared image checks, and it cannot overlap a detected person. Comparable
competing poles are withheld for every color search.

Bidirectional optical flow supplies an association hint. Each published point
comes from that frame's measured rim, within eight analysis pixels of the hint.
Missing rims stay absent. Publication requires at least five consecutive source
frames with support; scattered hits cannot accumulate into a track. Each actual
run starts its own initialization receipt.

## Flag-free cups

A lone pale fragment cannot locate the hole's center. A narrow candidate must
have a complete pale boundary enclosing a dark interior, and the current
interior pixels supply the center. Morphological joining is limited to the
existing two-pixel rim operation. Solid markers, incomplete rims and hollow
logos with turf inside are withheld. Broad pale candidates remain ambiguity
blockers. Existing ball-overlap, camera-registration and eighteen-frame
consecutive-support checks still apply.

The gate intentionally loses coverage when the full boundary is unresolved.
Large or partly occluded flag-free cups still need a better proposal/localization
method. Color thresholds can also reject dry or shaded turf. These are explicit
limitations, not calibrated probabilities or independent accuracy claims.

## Receipts and verification

Published rows include `target_evidence` with `provenance: current_pixels`, the
geometry method and the analysis coordinate space. The native `target` point
remains compatible with the renderer; the enclosing observation document
retains its analysis scale. Flag proposals include rim bounds, turf fraction and
shaft width. Flat candidates record why a complete interior was unresolved.
Source hashes, frame numbers, planner receipts and media verification remain
in the existing output files.

On a four-clip development regression set, the gate removed every diagnosed
false lock on broadcast graphics and background signs while preserving existing
ball, body and clubhead observations. These clips were already used for
development; AI visual checks are diagnostic, and independent precision, recall
and center-error metrics are unavailable.
