# Running a BeyondMimic ONNX policy as a named skill

**Proposal, 2026-11-22.** Reviewed against MicroDuck `56424efe` and the `robot-student`
exporter at `38f4518`. The runtime now supports the walk checkpoint from run
`09823fefe9206e3b`. [Install and run the walk skill](../design/policy-channel-design.md#105-beyondmimic-walk).

## Next step — let the stock gait balance the duck before playback

**Proposed for the walk checkpoint, 2026-12-21.** Replace the [current preparation
ramp](../../duck-control/src/policy/beyond_mimic.rs) with a stability check while the
stock gait still controls the legs. Test a direct switch to BeyondMimic at frame zero.

**Why the ramp can fail.** `clip_start_joint_positions_rad` describes the joint angles
in the reference motion. Under load, the servos may need different targets to hold those
angles against gravity. During the ramp neither policy is correcting the duck's balance.
Loosening the joint tolerance would let playback start while the duck is tipping.
Holding the trunk changes the load on the feet and can trigger the pickup detector,
which aborts the skill. Keep physical support for catching a fall during testing.

In a preliminary Python replay in MuJoCo at 7.4 V, the fall predictor fired after
0.84 s, before the first inference. Even with the trunk fixed upright, head pitch
stayed 0.132 rad from its reference, outside the 0.08 rad tolerance. Direct starts
completed the clip at 6.5 V and 7.4 V, but the fall predictor fired mid-clip at 8.2 V.
These runs used the exported ONNX, an approximation of the BAM actuator and the
`STAND` keyframe held for 100 ms. They did **not** exercise the live stock gait,
pickup detector, Rust loop or hardware.

1. **Keep balancing.** In [the controller](../../robotd/src/control.rs), reserve the
   skill as busy and command zero twist through the normal gait selection. Preserve the
   gait's feedback, filters and recurrent state. Keep fall and pickup detection active.
   Leave the clip clock at zero and the starting orientation unset.
2. **Wait for a stable stance.** As a first experiment, require trunk tilt within 10°
   of upright, low gyro magnitude and low leg joint speeds for 200 ms (10 consecutive
   fresh samples at 50 Hz). Calibrate the speed thresholds from standing and stopping
   traces. Restart the count on movement. After 2 s without settling, cancel the request,
   report the reason and leave the gait in control. Preserve the existing interruption
   handling for sensor loss, pickup, falls and disable.
3. **Switch directly.** On the qualifying sample, run frame zero as described below,
   without interpolating targets or blending policy outputs. Repeat preparation on replay.

Test the handover from the actual stock gait both at rest and after walking. Sweep
battery voltage and check the first target change, trunk tilt, clip completion and
return to gait. If entry remains unreliable, train in `robot-student` from measured
stock-gait standing states, optionally adding a short stand-to-walk lead-in to the clip.

## What belongs in each repository

Keep training, the reference clip, observation normalization, heading alignment and the
ONNX exporter in `robot-student`. Add support for one tracking-policy contract to the
existing MicroDuck skill runner. Keeping the daemon patch local to skill execution makes
it easier to follow upstream releases. Once that support is installed, a new clip or
checkpoint using the same contract is a model and configuration update.

- **Registration and invocation already exist.** A skill names an ONNX policy and says how
  long it drives before handing back to a gait. Kicks and the roulade use this mechanism.
  An owner registers a compatible file with `duckctl policy skill`, lists skills with
  `duckctl policy skills`, and triggers one with `duckctl do <name>`. [Named skills](../design/policy-channel-design.md#10-skills-what-a-robot-can-be-asked-to-do) · [Owner commands](../robot/duckctl.md#giving-it-a-name)
- **Registration alone cannot run this export.** The loader accepts a 61-float observation
  and 14 raw actions, with optional LSTM state. A named skill receives a fixed command
  during its hold. Its duration determines when it ends. The observation includes gyro and
  projected gravity but omits the full trunk rotation, including heading. [Model contract](../recurrent-policies.md#model-contract) · [Observation layout](../../duck-control/src/obs.rs) · [Controller](../../robotd/src/control.rs)
- **An entirely external controller is a different deployment.** A client can read robot
  state and request a skill, but the public API has no call for sending all 14 joint targets
  each tick. A standalone controller would have to take exclusive ownership of the motor bus
  with `robotd` stopped and handle motor safety and handover itself. Keeping `robotd` as the
  motor owner lets this skill run alongside the stock gaits. [Motor authority](../design/architecture.md#6-safety-and-authority) · [Bus ownership](../design/robotd-design.md#11-the-bus-and-who-owns-the-port)

## The export to support

The current MicroDuck actor uses the following batch-one float32 tensors. These are the
names and shapes expected from the exporter source. Re-export the intended checkpoint and
inspect the resulting ONNX graph before pinning the Rust loader and its fixture to them.
The saved stand-up artifacts inspected during this review (`policy.onnx` and
`standup_7000.onnx`) both take a single `measured_anchor_rotation` and omit the initial
rotation. Use a fresh export for the two-rotation contract. [Exporter][exporter] · [MicroDuck actor configuration][actor]

| Tensor | Shape | Meaning at the robot |
|---|---|---|
| `motion_time` | `[1]` | Seconds into the embedded clip, starting at zero on the first playback tick. |
| `initial_anchor_rotation` | `[1, 4]` | Measured `trunk_base`-to-world unit quaternion, scalar first (`w, x, y, z`). Capture once when playback begins and retain it for the run. |
| `anchor_rotation` | `[1, 4]` | Current anchor-to-world quaternion in the same frame. Both rotation inputs use the same sample on tick zero. |
| `imu_angular_velocity`, `projected_gravity` | `[1, 3]` each | Trunk-frame angular velocity in rad/s and the world-down unit vector expressed in the trunk frame. |
| `servo_encoder_position_offsets`, `servo_encoder_velocities` | `[1, 14]` each | Measured servo angles relative to the training encoder defaults (rad), and measured velocities (rad/s), in training servo order. |
| `previous_action` | `[1, 14]` | Absolute servo targets in radians. Use the exported reset action on the first tick and the preceding graph output thereafter. |
| `control` (output) | `[1, 14]` | Absolute servo position targets in radians, in the same order, excluding the mouth. |

The graph samples the reference joints and orientation at `motion_time`, aligns the clip
using the starting yaw, and computes the actor's rotation error from the current quaternion.
The daemon already has a trunk-to-world quaternion in each IMU sample. Verify the frame,
axis signs, servo order and encoder defaults against training with a shared input trace.
[Tracking wrapper][wrapper] · [Trunk IMU](../../duck-control/src/imu.rs)

The exporter embeds `duration_seconds`, `clip_start_joint_positions_rad`, and
`initial_previous_action_rad` under `robot_student.policy_contract` and writes a matching
`.contract.json` for inspection. Use the embedded values from the loaded model. Training
defines the reference pose and the reset action independently. [Export metadata][metadata]

## Proposed playback inside robotd

1. **Prepare.** Apply the existing skill-start eligibility checks and wait for stable
   standing under the stock gait as proposed above. Leave the mouth under its existing
   controller.
2. **Run.** Use the sample that completes the stability check for both rotation inputs
   and seed `previous_action` from `initial_previous_action_rad`. On later ticks, refresh
   the live measurements and feed back the last successful graph output. Use the training cadence of
   50 Hz, with clip time `tick / 50` seconds. Advance on successful playback steps and use
   the clip duration to determine the final sample. Preparation consumes none of that duration.
3. **Apply absolute targets.** Map the 14 outputs into the existing joint-target and safety
   path. The stock policy conversion adds the home pose and multiplies by action scale,
   including voltage-dependent scaling. Applying that conversion to `control` would change
   the commanded angles. Match the training gains and filtering, and preserve the existing
   joint limits and motor ownership. [Target conversion](../../robotd/src/control.rs) · [Safety](../design/robotd-design.md#24-safety)
4. **Finish or abort.** Confirm that the clip ends in a gait-ready pose or provide a defined
   transition into one. Seed gait feedback and filters in the gait's own units on handover.
   The existing unwind sends a constant twist, an input this graph does not consume. On
   pause, cancellation, invalid sensor data or inference failure, use the
   controller's hold or recovery path and report the stage and reason. A restart, including
   a chained replay, repeats preparation, resets the clock and feedback, and samples the
   initial rotation again.

The walk keeps the [gait reflexes](../design/policy-channel-design.md#102-what-stays-in-the-daemon)
active throughout. A stand-up clip needs its own admissible starting posture, fall
handling and verified ending before it can be used for recovery.

## Implementation scope

- In [the loader](../../duck-control/src/policy.rs), validate the tracking signature, finite
  outputs and embedded metadata, including duration, vector lengths and joint limits. Use
  the same validation on registration, startup and reload. Limit this contract to named
  skills. Keep the existing feed-forward and LSTM paths for their current callers.
- Let [the controller](../../robotd/src/control.rs) manage preparation and the handover.
  Keep the playback clock, latched quaternion and tracking feedback together in the
  [adapter](../../duck-control/src/policy/beyond_mimic.rs). Reuse the existing control tick
  and motor-write path. Keep clip samples and model-specific math in the exported graph.
- Use the existing skill name, path and registration route. For the first implementation,
  set the registered duration from the exported duration and check that they agree when
  loading the skill. If stability thresholds and timing become per-skill settings,
  preserve them across [configuration edits](../../robotd-params/src/edit.rs)
  and [partial skill updates](../../robotd/src/main.rs). The manifest's `entry_pose` is a
  display label. [Skill parameters](../../robotd-params/src/lib.rs) · [Manifest fields](../policy-manifest.md#fields)
- The preparation change keeps the walk's existing tensor and output semantics (model
  API 4). A published model should declare that requirement. Use the existing skill route
  for local ONNX files. If publishing through the Hub, check its observation-width and
  command-encoding validation against the new contract. Bump IPC `API_VERSION` if the wire
  request or report changes, and document the matching install. [Policy manifest](../policy-manifest.md) · [Repository version rules](../../AGENTS.md)

## Validation and delivery

- Compare a multi-tick Rust rehearsal with the reference exporter on identical sensor
  samples. Include a nonzero starting yaw, a subsequent turn and non-home joint targets.
  Compare both graph outputs and the targets sent to fake I/O. This catches swapped
  quaternions, an incorrect feedback seed and a second application of home or scale.
- Update the [fake I/O tests](../../robotd/src/tests/beyond_mimic.rs) to verify that the
  gait drives throughout preparation, motion resets the stability count and a timeout
  never runs the clip. Cover cancellation, sensor loss, replay, handover and reload.
  Check that the first tracking inference sees time zero, both rotations
  match on that tick, and later ticks keep the starting rotation fixed. Cover stock skills
  and configuration round trips in the same regression suite.
- Rehearse in simulation, then measure the whole 20 ms control loop on the board and
  verify the entry and exit postures with physical support. Install the runtime change
  before deploying the model. Use a release or dev build that includes it, accounting for
  automatic updates when testing a branch. Subsequent compatible exports can use the
  existing skill registration and reload workflow. [Contributing](../../CONTRIBUTING.md) · [Updater design](../design/updater-design.md)

[exporter]: https://github.com/matthieucoquet/robot-student/blob/38f45184d28c8490bb8bcd473ea418a18ee3562b/src/robot_student/run/onnx_export.py
[actor]: https://github.com/matthieucoquet/robot-student/blob/38f45184d28c8490bb8bcd473ea418a18ee3562b/experiment/microduck/learner.py
[wrapper]: https://github.com/matthieucoquet/robot-student/blob/38f45184d28c8490bb8bcd473ea418a18ee3562b/src/robot_student/export/beyond_mimic_policy.py
[metadata]: https://github.com/matthieucoquet/robot-student/blob/38f45184d28c8490bb8bcd473ea418a18ee3562b/src/robot_student/export/policy_contract.py
