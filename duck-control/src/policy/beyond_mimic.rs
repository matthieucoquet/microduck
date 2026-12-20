//! Playback of the MicroDuck BeyondMimic walk exported by robot-student.
//! Its BAM encoder reference equals the reset action for this checkpoint.
//! Neither that convention nor its 50 Hz sampling rate is encoded in the tensor shapes.

use super::{PolicyError, shape_error};
use crate::{ACTION_LEN, ImuData, Observation, Sensors};
use ort::session::Session;
use ort::value::TensorRef;
use serde::Deserialize;
use std::path::Path;

pub(super) const MODEL_SHA256: [u8; 32] = [
    0x2b, 0x77, 0x61, 0x26, 0x0c, 0xfd, 0x6f, 0xba, 0x59, 0x8c, 0x0f, 0xca, 0x16, 0xab, 0x4f, 0xd5,
    0xfa, 0x7b, 0x43, 0x73, 0xdd, 0x41, 0x2f, 0xc2, 0x85, 0x5c, 0xd2, 0x6b, 0x37, 0x04, 0x57, 0x89,
];
pub const WALK_CLIP_HZ: u32 = 50;
const RAMP_TICKS: u32 = 25;
const SETTLE_TICKS: u32 = 5;
const PREP_TIMEOUT_TICKS: u32 = 100;
const SETTLE_RAD: f32 = 0.08;
type Joints = [f32; ACTION_LEN];

#[derive(Deserialize)]
struct Contract {
    duration_seconds: f32,
    clip_start_joint_positions_rad: Joints,
    initial_previous_action_rad: Joints,
}

#[derive(Clone, Copy, Default)]
enum Playback {
    #[default]
    Start,
    Prepare {
        from: Joints,
        tick: u32,
        settled: u32,
    },
    Play {
        initial: [f32; 4],
        previous: Joints,
        tick: u32,
    },
}

pub(super) struct WalkClip {
    contract: Contract,
    playback: Playback,
}

pub struct ClipStep {
    pub targets: Joints,
    pub preparing: bool,
    pub finished: bool,
}

impl WalkClip {
    pub(super) fn load(session: &Session, path: &Path) -> Result<Self, PolicyError> {
        let metadata = session.metadata().map_err(|source| PolicyError::Load {
            path: path.into(),
            source,
        })?;
        let json = metadata
            .custom("robot_student.policy_contract")
            .unwrap_or_default();
        let contract = serde_json::from_str(&json).map_err(|e| {
            shape_error(
                path,
                "robot_student.policy_contract",
                "walk clip metadata",
                e.to_string(),
            )
        })?;
        Ok(Self {
            contract,
            playback: Playback::Start,
        })
    }

    pub(super) fn duration(&self) -> f64 {
        self.contract.duration_seconds.into()
    }

    pub(super) fn reset(&mut self) {
        self.playback = Playback::Start;
    }

    pub(super) fn carry_over(&mut self, from: &Self) {
        self.playback = from.playback;
    }

    pub(super) fn warm(&self, session: &mut Session) -> Result<(), PolicyError> {
        self.control(
            session,
            &Sensors::default(),
            0.0,
            [1., 0., 0., 0.],
            self.contract.initial_previous_action_rad,
        )
        .map(drop)
    }

    pub(super) fn step(
        &mut self,
        session: &mut Session,
        sensors: &Sensors,
    ) -> Result<ClipStep, PolicyError> {
        let fail = |reason: &str| PolicyError::Inference(format!("BeyondMimic walk: {reason}"));
        let measured = Observation::gather_action(&sensors.positions);
        let imu = &sensors.imu;
        let norm_sq: f64 = imu.quat.iter().map(|q| q * q).sum();
        if !(0.99..=1.01).contains(&norm_sq)
            || !measured
                .iter()
                .chain(&Observation::gather_action(&sensors.velocities))
                .all(|v| v.is_finite())
            || !imu
                .gyro
                .iter()
                .chain(&imu.gravity)
                .all(|v| (*v as f32).is_finite())
        {
            return Err(fail("invalid joint or IMU sample"));
        }

        let (from, tick, settled) = match self.playback {
            Playback::Start => (measured, 0, 0),
            Playback::Prepare {
                from,
                tick,
                settled,
            } => (from, tick, settled),
            Playback::Play {
                initial,
                previous,
                tick,
            } => {
                return self.play_frame(session, sensors, initial, previous, tick);
            }
        };
        let pose = self.contract.clip_start_joint_positions_rad;
        let close = tick >= RAMP_TICKS
            && (0..ACTION_LEN).all(|i| (measured[i] - pose[i]).abs() <= SETTLE_RAD);
        let settled = if close { settled + 1 } else { 0 };
        if settled == SETTLE_TICKS {
            // The final settling sample also supplies the anchor for frame zero.
            return self.play_frame(
                session,
                sensors,
                imu.quat.map(|q| q as f32),
                self.contract.initial_previous_action_rad,
                0,
            );
        }
        if tick >= PREP_TIMEOUT_TICKS {
            return Err(fail("timed out settling at the clip start pose"));
        }
        self.playback = Playback::Prepare {
            from,
            tick: tick + 1,
            settled,
        };
        let fraction = (tick as f32 / RAMP_TICKS as f32).min(1.0);
        Ok(ClipStep {
            targets: std::array::from_fn(|i| from[i] + fraction * (pose[i] - from[i])),
            preparing: true,
            finished: false,
        })
    }

    fn play_frame(
        &mut self,
        session: &mut Session,
        sensors: &Sensors,
        initial: [f32; 4],
        previous: Joints,
        tick: u32,
    ) -> Result<ClipStep, PolicyError> {
        let time = (tick as f32 / WALK_CLIP_HZ as f32).min(self.contract.duration_seconds);
        let targets = self.control(session, sensors, time, initial, previous)?;
        self.playback = Playback::Play {
            initial,
            previous: targets,
            tick: tick + 1,
        };
        Ok(ClipStep {
            targets,
            preparing: false,
            finished: time >= self.contract.duration_seconds,
        })
    }

    fn control(
        &self,
        session: &mut Session,
        sensors: &Sensors,
        time: f32,
        initial: [f32; 4],
        previous: Joints,
    ) -> Result<Joints, PolicyError> {
        let fail = |e: ort::Error| PolicyError::Inference(format!("BeyondMimic walk: {e}"));
        let ImuData {
            quat,
            gyro,
            gravity,
        } = sensors.imu;
        let angles = Observation::gather_action(&sensors.positions);
        let offsets: Joints =
            std::array::from_fn(|i| angles[i] - self.contract.initial_previous_action_rad[i]);
        let velocity = Observation::gather_action(&sensors.velocities);
        let quat = quat.map(|x| x as f32);
        let gyro = gyro.map(|x| x as f32);
        let gravity = gravity.map(|x| x as f32);
        fn row<const N: usize>(data: &[f32; N]) -> ort::Result<TensorRef<'_, f32>> {
            TensorRef::from_array_view(([1, N], data.as_slice()))
        }
        let time = [time];
        let outputs = session
            .run(ort::inputs![
                "motion_time" => TensorRef::from_array_view(([1], time.as_slice())).map_err(fail)?,
                "initial_anchor_rotation" => row(&initial).map_err(fail)?,
                "anchor_rotation" => row(&quat).map_err(fail)?,
                "imu_angular_velocity" => row(&gyro).map_err(fail)?,
                "projected_gravity" => row(&gravity).map_err(fail)?,
                "servo_encoder_position_offsets" => row(&offsets).map_err(fail)?,
                "servo_encoder_velocities" => row(&velocity).map_err(fail)?,
                "previous_action" => row(&previous).map_err(fail)?,
            ])
            .map_err(fail)?;
        let (_, data) = outputs["control"]
            .try_extract_tensor::<f32>()
            .map_err(fail)?;
        data.try_into()
            .ok()
            .filter(|a: &Joints| a.iter().all(|x| x.is_finite()))
            .ok_or_else(|| {
                PolicyError::Inference("BeyondMimic walk: expected 14 finite targets".into())
            })
    }
}
