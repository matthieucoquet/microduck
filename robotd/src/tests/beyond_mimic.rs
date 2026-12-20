//! Run with ONNX Runtime installed: cargo test -p robotd beyond_mimic -- --ignored
use super::*;
use duck_control::{ACTION_LEN, Observation, Sensors};

const MODEL_DIR: &str = "../duck-control/models/beyondmimic-walk-09823fefe9206e3b";
const NAME: &str = "beyondmimic-walk";

#[derive(serde::Deserialize)]
struct Contract {
    duration_seconds: f64,
    clip_start_joint_positions_rad: [f32; ACTION_LEN],
}

// Exercise the same config write and load used by duckctl and by a subsequent boot.
fn register_walk(path: &Path, gait_fixture: &str) -> Contract {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let model = root.join(MODEL_DIR).join("policy.onnx");
    let contract: Contract =
        serde_json::from_slice(&std::fs::read(model.with_extension("contract.json")).unwrap())
            .unwrap();
    assert!(
        duck_control::policy::validate(&model).is_err(),
        "a clip cannot drive the gait slot"
    );
    let gait = root
        .join("../duck-control/tests/fixtures")
        .join(gait_fixture);
    std::fs::write(path, format!(
        "[policy]\nwalk = {gait:?}\nstand = 'none'\nsitstand = 'none'\nground_pick = 'none'\nkick_left = 'none'\nkick_right = 'none'\nroulade = 'none'\n"
    )).unwrap();
    let state = RobotState::new(&Params::load(path, false).unwrap(), path, false, false);
    let mut req = proto::SkillParams {
        name: NAME.into(),
        path: Some(model.display().to_string()),
        duration: Some(1.),
        ..Default::default()
    };
    let intents = Intents::default();
    assert!(
        !set_skill_request(&req, &state, &intents).accepted,
        "wrong clip duration"
    );
    req.duration = Some(contract.duration_seconds);
    let ack = set_skill_request(&req, &state, &intents);
    assert!(ack.accepted, "{ack:?}");
    contract
}

fn registered_walk(gait_fixture: &str) -> (Controller, Contract) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("robotd.toml");
    let contract = register_walk(&path, gait_fixture);
    let params = Params::load(&path, false).unwrap();
    let mut c = try_controller(&params.policy.resolved(), true, params.period())
        .unwrap()
        .unwrap();
    assert_eq!(c.skill_names(), [NAME]);
    assert_eq!(c.start_skill(0, None), Ok(true));
    (c, contract)
}

// Only a standing, unaimed start matches the walk export, including on a config reload.
#[test]
fn beyond_mimic_start_settings_match_the_export() {
    let mut skill = params::SkillDef {
        name: NAME.into(),
        duration: 17.0,
        ..Default::default()
    };
    assert!(check_walk_clip(&skill, 17.0).is_ok());
    skill.entry_pose = params::EntryPose::Seated;
    assert!(check_walk_clip(&skill, 17.0).is_err());
    skill.entry_pose = params::EntryPose::Standing;
    skill.command_min = Some([-1.0; 3]);
    skill.command_max = Some([1.0; 3]);
    assert!(check_walk_clip(&skill, 17.0).is_err());
}

// The graph determines the required rate. A renamed clip and a stock skill named
// "beyondmimic-walk" must get the same answer at the socket and at the scheduler.
#[test]
#[ignore = "requires ONNX Runtime >= 1.23"]
fn beyond_mimic_refuses_the_wrong_rate_before_queuing_or_starting() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("robotd.toml");
    register_walk(&path, "feedforward.onnx");
    let mut params = Params::load(&path, false).unwrap();
    params.control.hz = 100;
    let mut cfg = params.policy.resolved();
    cfg.skills[0].name = "clip-alias".into();
    cfg.skills.push(params::SkillDef {
        name: NAME.into(),
        path: Some(cfg.walk.clone()),
        duration: 1.0,
        ..Default::default()
    });

    let state = RobotState::new(&params, &path, false, false);
    let mut controller = build_controller(&cfg, true, &state).unwrap();
    let intents = Intents::default();
    intents.set_enabled(true);
    state.homed.store(true, Ordering::Relaxed);
    let request = |name: &str| -> proto::IntentResult {
        dispatch(
            &state,
            &intents,
            proto::Id::Number(1),
            &proto::Call::RobotDo(proto::DoParams {
                skill: name.into(),
                command: None,
            }),
        )
        .result_as()
        .unwrap()
    };

    let refusal = request("clip-alias");
    assert!(!refusal.accepted);
    assert!(!intents.take_skills().any());
    let reason = controller.start_skill(0, None).unwrap_err();
    assert!(reason.contains("control.hz = 50"));
    assert_eq!(refusal.reason.as_deref(), Some(reason));
    assert!(!controller.busy());

    assert!(request(NAME).accepted);
    assert_eq!(controller.start_skill(1, None), Ok(true));
}

// Reference frames from Python ONNX Runtime, with the sensor values below. Changing
// heading on tick one catches both a re-latched start and a stale current quaternion.
const FIRST: [f32; 14] = [
    -0.0697409, -0.1052314, -0.3213471, -0.0755859, 0.6992836, 0.2442121, 0.2186794, 0.0170363,
    -0.0991438, 0.2785197, 0.2189824, 0.189225, 0.0307384, -0.4607672,
];
const SECOND: [f32; 14] = [
    -0.2411469, 0.0851212, 0.1312034, -0.1483122, 0.522164, 0.2650588, 0.1118412, 0.1310587,
    -0.0107899, 0.0699045, -0.0783368, 0.4931183, 0.0170911, -0.7300446,
];

#[test]
#[ignore = "requires ONNX Runtime >= 1.23"]
fn beyond_mimic_matches_motor_frames_and_returns_to_gait() {
    let (mut controller, meta) = registered_walk("mouth_policy_owned.onnx");
    let mut bus = Safety::new(FakeIo::at(DEFAULT_POSITION), SafetyConfig::default());
    let mut count = 0;
    let frames = (meta.duration_seconds * 50.).ceil() as usize + 1;
    let start = Observation::scatter_action(&meta.clip_start_joint_positions_rad);
    for tick in 0..950 {
        let mut sensors = bus.read().unwrap();
        sensors.imu.gyro = [0.03, -0.05, 0.09];
        sensors.imu.quat = if count == 0 {
            [0.8, 0., 0., 0.6]
        } else {
            [0.6, 0., 0., 0.8]
        };
        sensors.velocities = Observation::scatter_action(&std::array::from_fn(|i| i as f32 * 0.03));
        if count == 1 {
            // Hold the encoder reading fixed for the second reference frame.
            sensors.positions = start;
        }
        if count == frames {
            // A servo ended short of its command. The fixture gait asks for zero
            // on this joint, so its first filtered target reveals the filter anchor.
            sensors.positions[0] = 0.3;
            sensors.imu.gyro[0] = 0.0;
        }
        let step = controller
            .step(&sensors, &Default::default(), false, 0.02, 1.25)
            .unwrap();
        bus.apply(step.targets, DEFAULT_POSITION, step.gain)
            .unwrap();
        let sent = bus.read().unwrap().positions;
        match step.label.as_ref() {
            "walk" => {
                assert!(step.drives_mouth, "the mouth-owning gait has resumed");
                assert!((sent[0] - 0.3 * (1.0 - 0.7)).abs() < 1e-6);
                break;
            }
            "beyondmimic-walk:prepare" => {
                assert_eq!(count, 0);
                if tick == 0 {
                    assert_eq!(
                        Observation::gather_action(&sent),
                        Observation::gather_action(&DEFAULT_POSITION)
                    );
                }
            }
            NAME => {
                assert!(step.busy && controller.watch_gait_reflexes());
                assert_eq!(step.gain, 200);
                assert!(!step.drives_mouth);
                if let Some(expected) = [FIRST, SECOND].get(count) {
                    for (actual, expected) in Observation::gather_action(&sent).iter().zip(expected)
                    {
                        assert!(
                            (actual - expected).abs() < 2e-5,
                            "tick {count}: {actual} vs {expected}"
                        );
                    }
                }
                assert_eq!(sent[duck_control::model::MOUTH_INDEX], 0.0);
                count += 1;
            }
            other => panic!("unexpected driver {other}"),
        }
    }
    assert_eq!(count, frames);
    assert!(!controller.busy());
    assert_eq!(controller.driving(), Some(Driving::Walk));
}

#[test]
#[ignore = "requires ONNX Runtime >= 1.23"]
fn beyond_mimic_aborts_and_prepares_again() {
    let (mut c, meta) = registered_walk("feedforward.onnx");
    let mut s = Sensors::default();
    let step = |c: &mut Controller, s: &Sensors| c.step(s, &Default::default(), false, 0.02, 1.0);
    // A servo which never reaches the requested pose must never start the clip.
    for _ in 0..100 {
        assert!(step(&mut c, &s).unwrap().label.ends_with(":prepare"));
    }
    assert!(
        step(&mut c, &s)
            .unwrap_err()
            .to_string()
            .contains("settling")
    );
    assert!(!c.busy());
    c.start_skill(0, None).unwrap();
    s.positions = Observation::scatter_action(&meta.clip_start_joint_positions_rad);
    // At the start pose, 25 ramp ticks and four settled samples still report preparation.
    for _ in 0..29 {
        assert!(step(&mut c, &s).unwrap().label.ends_with(":prepare"));
    }
    assert_eq!(
        step(&mut c, &s).unwrap().label,
        NAME,
        "the fifth settled sample produces frame zero"
    );
    c.stop_moves();
    c.start_skill(0, None).unwrap();
    assert!(step(&mut c, &s).unwrap().label.ends_with(":prepare"));
    s.imu.quat = [0.; 4];
    assert!(step(&mut c, &s).is_err());
    assert!(!c.busy());

    // A timed shutdown sit must take the joints before its rest-pose ramp begins.
    c.start_skill(0, None).unwrap();
    c.begin_shutdown_sit();
    assert!(c.is_sitting());
    assert!(!c.running_walk_clip());
}

// Replacing an unrelated gait must preserve the walk clip's current frame and feedback.
#[test]
#[ignore = "requires ONNX Runtime >= 1.23"]
fn beyond_mimic_carries_playback_across_a_gait_change() {
    let (mut current, contract) = registered_walk("feedforward.onnx");
    let (mut replacement, _) = registered_walk("mouth_policy_owned.onnx");
    let sensors = Sensors {
        positions: Observation::scatter_action(&contract.clip_start_joint_positions_rad),
        ..Default::default()
    };
    let tick = |c: &mut Controller| {
        c.step(&sensors, &Default::default(), false, 0.02, 1.0)
            .unwrap()
    };
    for _ in 0..30 {
        tick(&mut current);
    }
    assert_eq!(tick(&mut current).label, NAME);
    replacement.carry_over(&current);
    assert_eq!(tick(&mut replacement), tick(&mut current));
}

// After torque is lost, the first gait target must use fresh feedback even if a clip drove last.
#[test]
#[ignore = "requires ONNX Runtime >= 1.23"]
fn beyond_mimic_forget_starts_the_gait_with_fresh_feedback() {
    let (mut controller, _) = registered_walk("feedforward.onnx");
    let mut sensors = Sensors::default();
    let command = Default::default();
    controller
        .step(&sensors, &command, false, 0.02, 1.0)
        .unwrap();
    controller.forget();

    // This fixture's first action is gyro[0], which is zero. A clip handoff would
    // instead blend the first gait target with the displaced joint.
    sensors.positions[0] = 0.3;
    let gait = controller
        .step(&sensors, &command, false, 0.02, 1.0)
        .unwrap();
    assert_eq!(gait.label, "walk");
    assert_eq!(gait.targets[0], DEFAULT_POSITION[0]);
}

// A good read immediately after a dropped write must hand back to the gait.
// Advancing the clip would feed the undelivered action back into the graph.
#[tokio::test]
#[ignore = "requires ONNX Runtime >= 1.23"]
async fn beyond_mimic_failed_motor_write_ends_preparation_or_playback() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("robotd.toml");
    register_walk(&path, "feedforward.onnx");
    let params = Params::load(&path, false).unwrap();
    let state = Arc::new(RobotState::new(&params, &path, false, false));
    let mut frames = state.state_tx.subscribe();
    let intents = Arc::new(Intents::new());
    intents.set_enabled(true);
    let io = Flaky {
        inner: FakeIo::at(DEFAULT_POSITION),
        ..Default::default()
    };
    let fail_next_write = Arc::clone(&io.fail_next_write);
    let period = params.period();
    let handle = tokio::spawn(control_loop(
        io,
        Arc::clone(&state),
        Arc::clone(&intents),
        params,
        path,
        period,
        noop_poweroff(),
    ));

    tokio::time::timeout(Duration::from_secs(8), async {
        while frames.recv().await.unwrap().policy != "walk" {}
        for phase in ["beyondmimic-walk:prepare", "beyondmimic-walk"] {
            intents.request_skill(0);
            while frames.recv().await.unwrap().policy != phase {}
            frames = frames.resubscribe();
            fail_next_write.store(true, Ordering::Relaxed);
            let failed = frames.recv().await.unwrap();
            assert_eq!(failed.policy, phase);
            assert!(!fail_next_write.load(Ordering::Relaxed));
            let next = frames.recv().await.unwrap();
            assert_eq!(next.joints, failed.joints);
            assert_eq!(
                next.policy, "walk",
                "clip continued after a failed {phase} write"
            );
        }
    })
    .await
    .expect("the loop must reach each phase");
    state.shutdown.store(true, Ordering::Relaxed);
    handle.await.unwrap();
}
