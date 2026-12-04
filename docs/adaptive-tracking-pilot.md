# Adaptive tracking pilot

An opt-in, offline extension to the automatic shot worker. It plans where to
spend extra detection work per scene, reacquires the golfer and cup after
tracking loss, and can confirm ambiguous ball components with a bounded
DeepSeek classifier. The default upload service keeps `--adaptive off`.

```sh
python -m ghostcaddie.video.automatic_shot clip.mp4 --outdir out/adaptive --adaptive rules
python -m ghostcaddie.video.automatic_shot clip.mp4 --outdir out/planned  --adaptive deepseek
python -m ghostcaddie.video.automatic_shot clip.mp4 --outdir out/replay   --adaptive replay --plan-file recorded-plan.json
```

## Scene planning

A survey pass splits the clip at cuts, dissolves and viewpoint changes, then a
planner picks one predefined search profile per scene: `standard`,
`dense_ball`, `detail_person` or `balanced`, plus yellow-only or
yellow/white/red flagstick searches. A deterministic local controller executes
the plan in the detailed pass.

- `rules`: conservative local rule plans, no network.
- `deepseek`: one request per clip with at most two resized samples from each
  of the first eight scenes; remaining scenes and any provider failure fall
  back to rules.
- `replay`: re-executes a recorded plan after checking the source and survey
  image hashes; labelled `recorded_plan`, with zero live provider calls.

Plans cannot supply coordinates, name a golfer, alter analytics or change
evidence thresholds. They expire outside their exact scene and frame interval.
There are no network calls inside the frame loop. Extra work is capped at 90
neural/detail items per scene and 180 per clip.

## Cup publication

A flagstick or optical-flow position alone never publishes a cup. Each
published point must come from current rim or aperture geometry with turf
context and consecutive-frame support; ambiguous candidates are withheld. See
[cup publication from current pixels](cup-publication-gate.md) for the rules.

## Golfer and ball reacquisition

- **Golfer:** a masked torso descriptor from 30 action-acquired samples freezes
  the primary golfer's appearance for the clip. A unique compatible pose can
  reacquire that person after a cut, but only after three DeepSeek player-role
  checks on current clothing/equipment crops agree within 18 frames. Caddies,
  camera operators, uncertain verdicts and provider failures withhold the
  track. This is appearance association, not named player identification.
- **Ball:** neutral shaded components near the golfer, and moving white
  components in body-free green views, may be classified by DeepSeek. Three
  positive checks are required; any negative, separation failure, cut or
  provider failure ends support. Existing supported observations keep
  priority.

## DeepSeek provider (replaces the Claude CLI route)

The active workflow has no Claude transport; earlier `claude-cli` settings now
fail explicitly. DeepSeek is reached through OpenAI-compatible JSON Chat
Completions with no tools and no other-model fallback.

| Variable | Purpose |
|---|---|
| `DEEPSEEK_API_KEY` | Direct DeepSeek API connection |
| `FAIRWAY_DEEPSEEK_PROVIDER` | `deepseek` or `opencode-go` |
| `FAIRWAY_DEEPSEEK_VISION_MODEL` | Image-capable DeepSeek model |
| `FAIRWAYOS_BALL_VISION=deepseek` | Enables semantic ball confirmation |

Budgets per clip: 120 semantic candidates in batches of four, 90 s per call,
360 s total; role checks are limited to eight reacquired tracks and 180 s.
Cached decisions bind source, frame, component, image bytes, prompt and
provider/model. Credentials are never written to outputs.

## What has been validated

- Unit and integration tests cover malformed or coordinate-bearing plans,
  structured plan execution, provider fallback, scene expiry, shared work
  budgets, source isolation, default-pipeline pixel parity, flag-without-rim
  rejection, cup interaction, pose visibility and the DeepSeek transport.
- On a four-clip development regression set, the cup gate removed every
  diagnosed false lock on broadcast graphics and background signs while
  preserving all existing ball, body and clubhead observations. All 2,479
  exported frames kept source presentation times and bit-exact audio.
- Live DeepSeek planning and classification smoke calls succeeded.

## Limitations

These clips were already used for development, so results are not a held-out
evaluation. Publication counts measure how often the tracker asserts an
observation, not precision, recall or center error. AI visual reviews are
diagnostic, not ground truth. Partial flag-free cups are withheld, so cup
recall drops. There is no mid-pass replanning, calibrated probability,
real-time claim, physical speed or 3D measurement.

The runtime pins OpenCV 4.12.0.88 and NumPy 2.2.6 after an OpenCV 5.0.0 resize
crash on native 1080p crops.

## Next steps

1. Freeze a new, independently labelled evaluation set from different events.
2. Improve cup recall for large or partly occluded flag-free cups.
3. Add native-resolution ball proposals for putting and landing-green views.
4. Feed the planner track-loss reports instead of only scene samples.
