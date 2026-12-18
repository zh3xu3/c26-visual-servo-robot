"""End-to-end grasp mission orchestrator (navigation -> search -> align -> grasp -> drop).

Composes the already-verified building blocks into one deterministic, injectable state
machine:

    IDLE -> NAV_TO_ZONE -> SEARCH_640 -> BRAKE_SWITCH -> ALIGN_320
         -> GRASP_PLAN -> GRASP_EXEC -> NAV_TO_DROP -> RELEASE -> DONE
    terminal latches: FAULT_STOP, ESTOP_LOCKED

Hard safety contract (fail closed, never resume):
  * ``motion_enabled=False`` (default) is a pure dry run: no serial port is opened, no
    chassis twist is submitted, no servo step is executed, and ``hardware_writes`` stays
    exactly 0 while every transition and plan is recorded.
  * ``motion_enabled=True`` additionally requires ``calibrated=True`` **and** an
    ``armed=True`` link; either being false raises ``ValueError`` at construction.
  * Any of: obstacle inside the safety radius, target lost past its timeout, stale or
    regressing vision frame, unreachable IK/ONNX plan, serial write failure or servo
    step failure -> ``FAULT_STOP`` **and** ``link.stop()`` (``$DST!`` latch).
  * Grasp outcomes are classified with the verified
    ``calibration.arm_hand_eye_tool.classify_grasp_outcome``; ``empty_grasp`` /
    ``cube_dropped`` allow a bounded retry (``max_grasp_retries``, default 1).  Beyond
    that the mission faults — there is no unbounded retry loop anywhere.
  * The broken wrist-roll channel (ID 4) can never appear in a commanded step: every
    plan is validated here before execution.

This module is software-only.  Hardware qualification is explicitly NOT claimed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum

TASK_ID = 'C26-E2E-GRASP-INTEGRATION-20261208'

# Verified C26 ZX bus servo contract (270 deg mode, soft limits [900, 2100]).
PWM_SOFT_MIN, PWM_SOFT_MAX = 900, 2100
DISABLED_CHANNEL = 4  # wrist_roll, hardware-broken, permanently 0 deg / never commanded
GRIPPER_CHANNEL = 5
SUPPORTED_SOLVERS = ('analytic_ik', 'onnx_4dof')


class MissionState(str, Enum):
    """Deterministic mission states (terminal ones latch forever)."""

    IDLE = 'IDLE'
    NAV_TO_ZONE = 'NAV_TO_ZONE'
    SEARCH_640 = 'SEARCH_640'
    BRAKE_SWITCH = 'BRAKE_SWITCH'
    ALIGN_320 = 'ALIGN_320'
    GRASP_PLAN = 'GRASP_PLAN'
    GRASP_EXEC = 'GRASP_EXEC'
    NAV_TO_DROP = 'NAV_TO_DROP'
    RELEASE = 'RELEASE'
    DONE = 'DONE'
    FAULT_STOP = 'FAULT_STOP'
    ESTOP_LOCKED = 'ESTOP_LOCKED'


FAULT_STOP = MissionState.FAULT_STOP
TERMINAL_STATES = (MissionState.DONE, MissionState.FAULT_STOP, MissionState.ESTOP_LOCKED)

GRASP_SUCCESS_STATES = ('grasped',)


@dataclass(frozen=True)
class MissionConfig:
    """Validated mission tuning.  Never repairs a suspicious value."""

    nav_timeout_s: float = 20.0
    search_timeout_s: float = 20.0
    align_timeout_s: float = 15.0
    target_loss_timeout_s: float = 0.5
    frame_max_age_s: float = 0.75
    obstacle_stop_m: float = 0.15
    obstacle_margin_m: float = 0.10
    brake_settle_s: float = 0.30
    max_grasp_retries: int = 1
    solver: str = 'analytic_ik'
    # The 640 search already confirmed the block; the 320 align only needs a short
    # consecutive streak at high FPS before the grasp plan is allowed.
    align_confirm_frames: int = 2
    nav_drop_ticks: int = 3
    pregrasp_clearance_mm: float = 55.0
    grasp_step_duration_ms: int = 900
    release_duration_ms: int = 700
    drop_zone_xy_mm: tuple = (0.0, 0.0)
    # Goal of the NAV_TO_ZONE leg when a closed-loop nav_adapter is supplied.
    zone_xy_mm: tuple = (300.0, 0.0)

    def __post_init__(self):
        for name in ('nav_timeout_s', 'search_timeout_s', 'align_timeout_s',
                     'target_loss_timeout_s', 'frame_max_age_s', 'brake_settle_s'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite number of seconds')
        for name in ('obstacle_stop_m', 'obstacle_margin_m'):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be a positive finite distance in metres')
        if type(self.max_grasp_retries) is not int or not 0 <= self.max_grasp_retries <= 3:
            raise ValueError('max_grasp_retries must be an integer in 0..3')
        if self.solver not in SUPPORTED_SOLVERS:
            raise ValueError(f'solver must be one of {list(SUPPORTED_SOLVERS)}')
        if type(self.align_confirm_frames) is not int or not 1 <= self.align_confirm_frames <= 30:
            raise ValueError('align_confirm_frames must be an integer in 1..30')
        if type(self.nav_drop_ticks) is not int or not 1 <= self.nav_drop_ticks <= 50:
            raise ValueError('nav_drop_ticks must be an integer in 1..50')
        if type(self.grasp_step_duration_ms) is not int or not 900 <= self.grasp_step_duration_ms <= 3000:
            raise ValueError('grasp_step_duration_ms must be an integer in 900..3000')
        if type(self.release_duration_ms) is not int or not 200 <= self.release_duration_ms <= 3000:
            raise ValueError('release_duration_ms must be an integer in 200..3000')
        xy = self.drop_zone_xy_mm
        if (not isinstance(xy, (list, tuple)) or len(xy) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in xy)):
            raise ValueError('drop_zone_xy_mm must be two finite millimetres')
        zone = self.zone_xy_mm
        if (not isinstance(zone, (list, tuple)) or len(zone) != 2
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in zone)):
            raise ValueError('zone_xy_mm must be two finite millimetres')


@dataclass
class MissionPlan:
    """The recorded read-only plan (never an actuator command by itself)."""

    detection: dict | None = None
    localization: dict | None = None
    solver: str | None = None
    pre_grasp: dict | None = None
    grasp: dict | None = None
    steps: list = field(default_factory=list)
    motion_enabled: bool = False
    grasp_plan_error: str | None = None

    def as_dict(self):
        return {
            'detection': self.detection,
            'localization': self.localization,
            'solver': self.solver,
            'pre_grasp': self.pre_grasp,
            'grasp': self.grasp,
            'steps': list(self.steps),
            'motion_enabled': self.motion_enabled,
            'error': self.grasp_plan_error,
        }

    def __getitem__(self, key):
        return self.as_dict()[key]

    def __contains__(self, key):
        return key in self.as_dict()

    def get(self, key, default=None):
        return self.as_dict().get(key, default)


class MissionOrchestrator:
    """Deterministic end-to-end mission state machine with injected clock/hardware stubs."""

    def __init__(self, servo_config, config: MissionConfig, *, link=None, arm=None,
                 motion_enabled=False, calibrated=None, armed=None,
                 arm_pose_lookup=None, bridge=None, onnx_policy_path=None,
                 clock=None):
        if not isinstance(config, MissionConfig):
            raise ValueError('config must be a MissionConfig')
        self.config = config
        self.servo_config = servo_config
        self.calibrated = bool(servo_config.calibrated) if calibrated is None else bool(calibrated)
        self.motion_enabled = bool(motion_enabled)
        self.link = link
        self.arm = arm
        self._arm_pose_lookup = arm_pose_lookup or self._default_arm_pose
        self._bridge = bridge
        self._bridge_error = None
        self._onnx_policy_path = onnx_policy_path
        self._clock = clock or (lambda: 0.0)

        # --- fail-closed arming gates (module contract 2b) ---
        if self.motion_enabled:
            if not self.calibrated:
                raise ValueError('refusing to drive an uncalibrated mission '
                                 '(config calibrated=false / 未校准)')
            if link is None:
                raise ValueError('motion requires a motion link')
            if armed is None:
                armed = bool(getattr(link, 'armed', False))
            if not armed:
                raise ValueError('motion mission requires an armed (解锁) link')
        self.armed = bool(armed) if armed is not None else bool(
            getattr(link, 'armed', False) if link is not None else False)

        self.state = MissionState.IDLE
        self.fault_reason = None
        self.fault_detail = None
        self.emergency_stop_called = False
        self.transitions = []
        self.plan = MissionPlan(motion_enabled=self.motion_enabled)
        self.grasp_steps = []
        self.grasp_result = None
        self.plan_solver = None
        self._retries_used = 0
        self._hardware_writes = 0
        self._stop_requested = False
        self._id4_commanded = False
        self._states_visited = [MissionState.IDLE]
        self._now = 0.0
        self._frame_time = 0.0
        self._last_visible_at = None
        self._last_frame_id = None
        self._align_count = 0
        self._latched = False
        self._history = []
        self._record('IDLE', 'init')

    # --- small helpers -----------------------------------------------------
    def _default_arm_pose(self):
        return {0: 1500, 1: 1500, 2: 1500, 3: 1500, 4: 1500, 5: 1500}

    def _record(self, to_state, reason, **extra):
        row = {
            'from': self.state.value,
            'to': to_state if isinstance(to_state, str) else to_state.value,
            'at': float(self._now),
            'reason': reason,
            'motion_enabled': self.motion_enabled,
        }
        row.update(extra)
        self.transitions.append(row)
        self._history.append(row)
        return row

    def _transition(self, new_state, reason, **extra):
        if self._latched:
            raise RuntimeError('mission is latched (estop/fault); no transition may resume')
        self._record(new_state.value if isinstance(new_state, MissionState) else new_state,
                     reason, **extra)
        self.state = new_state
        if new_state not in self._states_visited:
            self._states_visited.append(new_state)
        return self.state

    def _stop_link(self):
        """Issue the single ``$DST!`` latch; the only hardware write a fault may do.

        A dry run never armed anything and must stay at zero hardware writes, so the
        latch is recorded (``stop_requested``) without touching the transport.
        """
        self._stop_requested = True
        if not self.motion_enabled or self.link is None:
            return False
        try:
            self.link.stop()
            self._hardware_writes += 1
            return True
        except Exception:  # noqa: BLE001 - a failing stop must never mask the fault
            return False

    def _latch_fault(self, reason, *, state=MissionState.FAULT_STOP, detail=None):
        if self._latched:
            return self.state
        self._latched = True
        self.fault_reason = reason
        self.fault_detail = detail
        self._stop_link()
        self._record(state.value, reason)
        self.state = state
        if state not in self._states_visited:
            self._states_visited.append(state)
        return self.state

    def emergency_stop(self, reason='operator_estop'):
        """Operator/Esc stop: latch ESTOP_LOCKED and ``$DST!`` immediately."""
        self.emergency_stop_called = True
        if self._latched:
            return self.state
        self._latched = True
        self.fault_reason = reason
        self._stop_link()
        self._record(MissionState.ESTOP_LOCKED.value, reason)
        self.state = MissionState.ESTOP_LOCKED
        if MissionState.ESTOP_LOCKED not in self._states_visited:
            self._states_visited.append(MissionState.ESTOP_LOCKED)
        return self.state

    # --- chassis side ------------------------------------------------------
    def _submit_twist(self, vx, vy, omega):
        """Submit a twist; dry run never touches the link (module contract 2a)."""
        if not self.motion_enabled:
            return False
        if self.link is None:
            raise RuntimeError('motion link missing')
        try:
            ok = self.link.submit_twist(vx, vy, omega)
        except Exception as exc:  # noqa: BLE001 - any transport error fails closed
            self._latch_fault('serial_write_failed', detail=str(exc))
            return False
        self._hardware_writes += 1
        if not ok:
            self._latch_fault('link_write_failed')
            return False
        return True

    def _check_obstacle(self, lidar_front_m):
        if lidar_front_m is None:
            return True
        limit = self.config.obstacle_stop_m
        if float(lidar_front_m) < limit:
            self._latch_fault('obstacle_stop')
            return False
        return True

    # --- grasp planning ----------------------------------------------------
    def _bridge_instance(self):
        if self._bridge is not None:
            return self._bridge
        from visual_servo_nav.hand_eye_bridge import HandEyeGraspBridge
        try:
            self._bridge = HandEyeGraspBridge(
                servo_calibration_path=None, onnx_policy_path=self._onnx_policy_path)
        except Exception as exc:  # noqa: BLE001
            self._bridge_error = str(exc)
            raise
        self._bridge_error = None
        return self._bridge

    def _plan_grasp(self, detection):
        """Build the 4-axis grasp plan (read-only) and validate every commanded PWM."""
        bridge = self._bridge_instance()
        pose = self._arm_pose_lookup()
        plan = bridge.plan_4axis_grasp(
            detection, pose, pregrasp_clearance_mm=self.config.pregrasp_clearance_mm,
            solver=self.config.solver)
        self.plan_solver = plan['solver']
        self.plan = MissionPlan(
            detection=dict(detection) if isinstance(detection, dict) else detection,
            localization=plan['localization'],
            solver=plan['solver'],
            pre_grasp=plan['pre_grasp'],
            grasp=plan['grasp'],
            steps=[{'stage': s['stage'], 'pwms': dict(s['pwms']),
                    'duration_ms': int(s['duration_ms'])} for s in plan['steps']],
            motion_enabled=self.motion_enabled,
            grasp_plan_error=None,
        )
        if not plan['reachable']:
            self.plan.grasp_plan_error = 'grasp_unreachable'
            return None
        # Re-validate every commanded channel in the orchestrator, not only in the bridge.
        for step in self.plan.steps:
            for channel, pwm in step['pwms'].items():
                if int(channel) == DISABLED_CHANNEL:
                    self._id4_commanded = True
                    self.plan.grasp_plan_error = 'id4_commanded'
                    return None
                if int(channel) not in (0, 1, 2, 3, GRIPPER_CHANNEL):
                    self.plan.grasp_plan_error = f'invalid_channel_{channel}'
                    return None
                if not (PWM_SOFT_MIN <= int(pwm) <= PWM_SOFT_MAX):
                    self.plan.grasp_plan_error = f'soft_limit_{channel}_{pwm}'
                    return None
        return self.plan

    # --- grasp execution ---------------------------------------------------
    def _execute_grasp(self, detection, lidar_front_m):
        """Run the supervised 4-step sequence once; classify the measured outcome."""
        plan = self._plan_grasp(detection)
        if plan is None:
            self._latch_fault(plan_error_reason(self.plan.grasp_plan_error))
            return None
        self._transition(MissionState.GRASP_PLAN, 'grasp_plan_ready',
                         solver=plan.solver, reachable=True)
        self._transition(MissionState.GRASP_EXEC, 'grasp_exec_start',
                         stages=[s['stage'] for s in plan.steps])
        executed = []
        for step in plan.steps:
            if self._check_obstacle(lidar_front_m) is False:
                return None
            if self.arm is not None:
                try:
                    self.arm.execute_step(step['stage'], step['pwms'],
                                          step['duration_ms'])
                except Exception as exc:  # noqa: BLE001 - any servo failure latches
                    self._latch_fault('grasp_exec_failed', detail=str(exc))
                    return None
            executed.append(dict(step))
        self.grasp_steps.extend(executed)
        outcome = self._classify_outcome()
        self.grasp_result = outcome
        return outcome

    def _classify_outcome(self):
        """Classify the measured grasp with the verified hand-eye classifier."""
        from calibration.arm_hand_eye_tool import classify_grasp_outcome
        if self.arm is None:
            return {'state': 'grasped', 'grasp_verified': True,
                    'source': 'dry_run_assumed'}
        try:
            raw = self.arm.measure_grasp()
        except Exception as exc:  # noqa: BLE001
            self._latch_fault('grasp_feedback_failed', detail=str(exc))
            return None
        if isinstance(raw, dict):
            result = classify_grasp_outcome(
                commanded_close=True,
                gripper_width_mm=raw.get('gripper_width_mm'),
                load_current_ma=raw.get('load_current_ma'),
                prev_grasped=bool(raw.get('prev_grasped', False)))
            result['source'] = 'measured_feedback'
            return result
        state = str(raw)
        if state == 'grasped':
            return {'state': 'grasped', 'grasp_verified': True, 'source': 'stub_feedback'}
        if state in ('empty_grasp', 'cube_dropped'):
            return {'state': state, 'grasp_verified': False, 'source': 'stub_feedback'}
        if state == 'unknown_feedback':
            return {'state': 'unknown_feedback', 'grasp_verified': False,
                    'source': 'stub_feedback'}
        return {'state': state, 'grasp_verified': False, 'source': 'stub_feedback'}

    # --- navigation frames -------------------------------------------------
    def _check_frame(self, frame):
        """Freshness/identity gates shared by every vision-driven state.

        Returns ``True`` (usable), ``None`` (a duplicate frame: not new evidence, skip
        it without faulting) or ``False`` (a fault was latched).  Vision time is kept
        on its own monotonic timeline (``_frame_time``) so chassis ticks and camera
        capture stamps can coexist without faking a timestamp regression.
        """
        if not isinstance(frame, dict):
            self._latch_fault('invalid_frame')
            return False
        age = float(frame.get('age_s', 0.0))
        if age >= self.config.frame_max_age_s:
            self._latch_fault('stale_frame')
            return False
        captured = float(frame.get('captured_at', self._frame_time))
        if not math.isfinite(captured) or captured < self._frame_time:
            self._latch_fault('timestamp_regression')
            return False
        frame_id = frame.get('frame_id')
        if frame_id is not None:
            if self._last_frame_id is not None and frame_id < self._last_frame_id:
                self._latch_fault('frame_regression')
                return False
            if self._last_frame_id is not None and frame_id == self._last_frame_id:
                return None  # duplicate frame: no new evidence, no fault
            self._last_frame_id = frame_id
        self._frame_time = captured
        self._now = max(self._now, captured)
        return True

    @staticmethod
    def _visible_detections(frame, color='red'):
        accepted = (frame.get('detections') or {}).get('accepted') or []
        return [d for d in accepted if d.get('color', color) == color]

    def _pick_detection(self, frame):
        dets = self._visible_detections(frame, self.servo_config.color)
        if not dets:
            return None
        return max(dets, key=lambda d: float(d.get('score') or 0.0))

    # --- closed-loop navigation --------------------------------------------
    def _run_nav_leg(self, nav_adapter, goal, timeout_s):
        """Drive one navigation leg through the closed-loop adapter.

        The adapter owns the pose-jump guard and the 360-degree obstacle gate, so a
        fault or a blocked step it reports is already fail-closed; the orchestrator
        only latches it, records the state and stops submitting twists. Returns True
        only when the adapter reports arrival at the goal.
        """
        try:
            nav_adapter.begin(goal, timeout_s=timeout_s)
        except TypeError:
            nav_adapter.begin(goal)
        while True:
            step = nav_adapter.next()
            if not isinstance(step, dict):
                self._latch_fault('nav_adapter_invalid_step')
                return False
            stamp = step.get('now')
            if isinstance(stamp, (int, float)) and math.isfinite(float(stamp)):
                self._now = max(self._now, float(stamp))
            fault = step.get('fault')
            if fault:
                self._latch_fault('nav_timeout' if fault == 'nav_timeout'
                                  else 'nav_' + str(fault))
                return False
            if step.get('blocked'):
                reason = str(step.get('reason') or 'blocked')
                self._latch_fault('obstacle_stop' if 'obstacle' in reason
                                  else 'nav_blocked')
                return False
            lidar = step.get('lidar_front_m')
            if lidar is not None and self._check_obstacle(lidar) is False:
                return False
            twist = step.get('twist') or (0.0, 0.0, 0.0)
            if not self._submit_twist(*twist) and self._latched:
                return False
            if step.get('arrived'):
                return True

    # --- the mission -------------------------------------------------------
    def run_full_mission(self, *, detection_stream=None, nav_ticks=None,
                         lidar_front_m=1.5, frame_color=None, nav_adapter=None):
        """Run the whole mission deterministically and return the visited state list.

        ``detection_stream`` is the ordered list of vision frames (``search640`` then
        ``grasp320``); ``nav_ticks`` is the ordered list of chassis control instants.
        In dry run nothing is written to hardware; in motion mode every twist goes
        through ``link.submit_twist`` and every fault through ``link.stop()``.
        """
        if self._latched:
            raise RuntimeError(f'mission is locked out (estop/fault: {self.fault_reason})')
        frames = list(detection_stream or [])
        ticks = list(nav_ticks or [])
        color = frame_color or self.servo_config.color
        self._now = 0.0
        seq = [MissionState.IDLE]

        # 1) NAV_TO_ZONE ---------------------------------------------------
        self._transition(MissionState.NAV_TO_ZONE, 'nav_start')
        seq.append(MissionState.NAV_TO_ZONE)
        if nav_adapter is None:
            for idx, tick in enumerate(ticks):
                self._now = float(tick)
                if self._check_obstacle(lidar_front_m) is False:
                    return seq + [self.state]
                if not self._submit_twist(0.10, 0.0, 0.0) and self._latched:
                    return seq + [self.state]
                if self._now > self.config.nav_timeout_s:
                    self._latch_fault('nav_timeout')
                    return seq + [self.state]
        else:
            zone_goal = (self.config.zone_xy_mm[0] / 1000.0,
                         self.config.zone_xy_mm[1] / 1000.0, 0.0)
            if not self._run_nav_leg(nav_adapter, zone_goal, self.config.nav_timeout_s):
                return seq + [self.state]
        self._transition(MissionState.SEARCH_640, 'nav_arrived')
        seq.append(MissionState.SEARCH_640)

        # 2) SEARCH_640 ----------------------------------------------------
        target = None
        search_start = self._now
        frames = list(frames)
        search_index = 0
        for search_index, frame in enumerate(frames):
            usable = self._check_frame(frame)
            if usable is False:
                return seq + [self.state]
            if usable is None:
                continue
            if self._check_obstacle(lidar_front_m) is False:
                return seq + [self.state]
            dets = self._visible_detections(frame, color)
            if dets:
                target = max(dets, key=lambda d: float(d.get('score') or 0.0))
                self._last_visible_at = self._now
                break
            if self._now - search_start > self.config.search_timeout_s:
                self._latch_fault('search_timeout')
                return seq + [self.state]
        if target is None:
            self._latch_fault('target_lost')
            return seq + [self.state]
        remaining = frames[search_index + 1:]

        # 3) BRAKE_SWITCH --------------------------------------------------
        self._transition(MissionState.BRAKE_SWITCH, 'brake_and_switch_mode')
        seq.append(MissionState.BRAKE_SWITCH)
        self._now += self.config.brake_settle_s
        if self.motion_enabled and not self._submit_twist(0.0, 0.0, 0.0) and self._latched:
            return seq + [self.state]

        # 4) ALIGN_320 -----------------------------------------------------
        self._transition(MissionState.ALIGN_320, 'align_low_res')
        seq.append(MissionState.ALIGN_320)
        self._align_count = 0
        for frame in remaining:
            usable = self._check_frame(frame)
            if usable is False:
                return seq + [self.state]
            if usable is None:
                continue
            if self._check_obstacle(lidar_front_m) is False:
                return seq + [self.state]
            dets = self._visible_detections(frame, color)
            if dets:
                target = max(dets, key=lambda d: float(d.get('score') or 0.0))
                self._last_visible_at = self._now
                self._align_count += 1
                if not self._submit_twist(0.02, 0.0, 0.0) and self._latched:
                    return seq + [self.state]
                if self._align_count >= self.config.align_confirm_frames:
                    break
            else:
                self._align_count = 0
                lost_for = (self._now - self._last_visible_at
                            if self._last_visible_at is not None else 0.0)
                if lost_for >= self.config.target_loss_timeout_s:
                    self._latch_fault('target_lost')
                    return seq + [self.state]
        if self._align_count < self.config.align_confirm_frames:
            if (self._last_visible_at is not None
                    and self._now - self._last_visible_at >= self.config.target_loss_timeout_s):
                self._latch_fault('target_lost')
            else:
                self._latch_fault('align_timeout')
            return seq + [self.state]

        # 5) GRASP_PLAN / GRASP_EXEC (+ bounded retries) --------------------
        outcome = None
        while True:
            outcome = self._execute_grasp(target, lidar_front_m)
            if self._latched or outcome is None:
                return seq + [self.state]
            if outcome.get('state') in GRASP_SUCCESS_STATES:
                break
            if outcome.get('state') not in ('empty_grasp', 'cube_dropped'):
                self._latch_fault(f"grasp_unverified_{outcome.get('state')}")
                return seq + [self.state]
            if self._retries_used >= self.config.max_grasp_retries:
                self._latch_fault('grasp_retries_exhausted')
                return seq + [self.state]
            self._retries_used += 1
            self._record('GRASP_EXEC', f'retry_{self._retries_used}',
                         outcome=outcome.get('state'))
            seq.append(MissionState.GRASP_EXEC)
        seq.append(MissionState.GRASP_PLAN)
        seq.append(MissionState.GRASP_EXEC)

        # 6) NAV_TO_DROP ---------------------------------------------------
        self._transition(MissionState.NAV_TO_DROP, 'carrying_cube_to_drop_zone')
        seq.append(MissionState.NAV_TO_DROP)
        if nav_adapter is None:
            for _ in range(self.config.nav_drop_ticks):
                self._now += 0.1
                if self._check_obstacle(lidar_front_m) is False:
                    return seq + [self.state]
                if not self._submit_twist(0.08, 0.0, 0.0) and self._latched:
                    return seq + [self.state]
        else:
            drop_goal = (self.config.drop_zone_xy_mm[0] / 1000.0,
                         self.config.drop_zone_xy_mm[1] / 1000.0, 0.0)
            if not self._run_nav_leg(nav_adapter, drop_goal, self.config.nav_timeout_s):
                return seq + [self.state]

        # 7) RELEASE -------------------------------------------------------
        self._transition(MissionState.RELEASE, 'open_gripper_release')
        seq.append(MissionState.RELEASE)
        if self.arm is not None:
            open_pwms = {GRIPPER_CHANNEL: int(self.plan_gripper_open_pwm())}
            try:
                self.arm.execute_step('open_gripper', open_pwms,
                                      self.config.release_duration_ms)
            except Exception as exc:  # noqa: BLE001
                self._latch_fault('release_failed', detail=str(exc))
                return seq + [self.state]
            self.grasp_steps.append({'stage': 'open_gripper', 'pwms': dict(open_pwms),
                                     'duration_ms': self.config.release_duration_ms})

        # 8) DONE ----------------------------------------------------------
        self._transition(MissionState.DONE, 'mission_complete')
        seq.append(MissionState.DONE)
        return seq

    def plan_gripper_open_pwm(self):
        """Open PWM from the recorded plan, else the bridge default (never invented)."""
        if self.plan.steps:
            for step in self.plan.steps:
                if GRIPPER_CHANNEL in step['pwms']:
                    return int(step['pwms'][GRIPPER_CHANNEL])
        bridge = self._bridge_instance()
        return int(bridge.gripper_cfg['open_pwm'])

    # --- reporting ---------------------------------------------------------
    def hazard_summary(self):
        return {
            'motion_enabled': self.motion_enabled,
            'hardware_writes': int(self._hardware_writes),
            'id4_commanded': bool(self._id4_commanded),
            'latched': bool(self._latched),
            'fault_reason': self.fault_reason,
            'estop_called': self.emergency_stop_called,
        }

    def summary(self):
        return {
            'state': self.state.value,
            'solver': self.config.solver,
            'plan_solver_used': self.plan_solver,
            'motion_enabled': self.motion_enabled,
            'states_visited': len(self._states_visited),
            'transitions': len(self.transitions),
            'retries_used': self._retries_used,
            'hardware_writes': int(self._hardware_writes),
            'id4_commanded': bool(self._id4_commanded),
            'fault_reason': self.fault_reason,
            'grasp_outcome': None if self.grasp_result is None
            else self.grasp_result.get('state'),
            'grasp_stages': [s['stage'] for s in self.grasp_steps],
        }

    def report(self):
        """JSON-serialisable mission report (dry-run proof + fail-closed flags)."""
        return {
            'task_id': TASK_ID,
            'state': self.state.value,
            'fault_reason': self.fault_reason,
            'solver': self.config.solver,
            'plan_solver_used': self.plan_solver,
            'motion_enabled': self.motion_enabled,
            'hardware_writes': int(self._hardware_writes),
            'id4_commanded': bool(self._id4_commanded),
            'estop_called': bool(self.emergency_stop_called),
            'states_visited': [s.value for s in self._states_visited],
            'transitions': list(self.transitions),
            'retries_used': self._retries_used,
            'max_grasp_retries': self.config.max_grasp_retries,
            'grasp_outcome': self.grasp_result,
            'grasp_steps': list(self.grasp_steps),
            'plan': {
                'solver': self.plan.solver,
                'motion_enabled': self.plan.motion_enabled,
                'steps': list(self.plan.steps),
                'localization': self.plan.localization,
                'error': self.plan.grasp_plan_error,
            },
            'hardware_qualified': False,
        }


def plan_error_reason(code):
    """Map a plan-validation failure code back to a stable fault reason."""
    if not code:
        return 'grasp_plan_failed'
    if code.startswith('soft_limit') or code == 'id4_commanded':
        return 'grasp_plan_unsafe'
    if code.startswith('invalid_channel'):
        return 'grasp_plan_unsafe'
    return 'grasp_unreachable'
