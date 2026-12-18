"""CLI entry point for visual servoing on one native VGA camera stream.

The default path is **fixed VGA**: the producer streams 640x480 continuously, the
far stage runs the existing 640x480 search detector on it, and the near stage
area-resamples the same original frame to canonical 320x240 for the frozen L
model. No ``H``/``L`` switch is ever sent, because there is no second mode.

``--legacy-dual-mode`` opts back into the older switchable 640x480 -> 320x240
path for comparison; it needs a bridge that supports ``/mode``.

Defaults to ``--dry-run`` (motion_enabled=False). Arming requires ``--armed``,
``--port <verified by-id path>``, and ``calibrated: true`` in config.

Safety inputs are explicit opt-ins:
  ``--require-stillstand``  refuse the stage handoff until wheel feedback proves
                            the chassis stopped (needs ``--feedback``).
  ``--obstacle-guard``      gate every commanded axis against a ``--scan`` source.
"""
import argparse
import json
from pathlib import Path
import sys
import time

from .arm_pose import PoseVerifier, command_and_verify_cruise
from .cli import DEFAULT_CONFIG, _guard_arming, _make_link, _wait_for_arm
from .config import load_config, parse_config
from .detectors import FixedVgaNearDetector, OnnxSearchDetector
from .dual_mode import DualModeConfig, DualModeCoordinator, command_arm_cruise_pose
from .obstacles import ObstacleGuard
from .pipeline import DetectorBridge, TraceWriter, load_detector
from .sources import DualModePiFrameSource, FixedVgaFrameSource, decode_rgb
from .stopping import PostZeroStopGate, StopConfirm


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', default=str(DEFAULT_CONFIG))
    parser.add_argument('--search-runtime', required=True,
                        help='runtime_search_640.json for 640x480 high-res search')
    parser.add_argument('--grasp-runtime', required=True,
                        help='runtime.json for frozen 320x240 high-FPS grasp')
    parser.add_argument('--color', choices=('red', 'blue'))
    parser.add_argument('--base-url', default='http://127.0.0.1:8092')
    parser.add_argument('--legacy-dual-mode', action='store_true',
                        help='use the older switchable 640x480->320x240 path '
                             '(requires a bridge with /mode) instead of fixed VGA')
    parser.add_argument('--enable-search-spin', action='store_true',
                        help='slowly rotate in place when target is not yet visible')
    parser.add_argument('--search-omega', type=float, default=0.15)
    parser.add_argument('--search-timeout', type=float, default=35.0)
    parser.add_argument('--y-switch-thresh', type=float, default=145.0)
    parser.add_argument('--move-arm-cruise', action='store_true',
                        help='command arm_cruise_pwm before chassis motion (armed only)')
    parser.add_argument('--arm-feedback',
                        help='JSONL of {captured_at,positions,age_s,seq} proving the cruise pose')
    parser.add_argument('--obstacle-guard', action='store_true',
                        help='gate each commanded axis against a 360-degree scan')
    parser.add_argument('--scan', help='JSONL file of {ranges,angle_min,angle_increment,mount_yaw,age_s}')
    parser.add_argument('--require-stillstand', action='store_true',
                        help='require fresh wheel feedback proving standstill before H->L')
    parser.add_argument('--feedback', help='JSONL file of {captured_at,wheel_speeds,age_s,seq}')
    parser.add_argument('--stillstand-samples', type=int, default=3)
    parser.add_argument('--arm-tolerance-pwm', type=float, default=25.0)
    parser.add_argument('--arm-timeout', type=float, default=3.0)
    parser.add_argument('--max-frames', type=int)
    parser.add_argument('--log-dir', help='directory receiving trace.jsonl')
    parser.add_argument('--dry-run', dest='dry_run', action='store_true', default=True)
    parser.add_argument('--armed', dest='dry_run', action='store_false')
    parser.add_argument('--port', help='verified /dev/serial/by-id STM32 controller path')
    return parser


class JsonlSource:
    """Replay recorded sensor JSONL; returns None once exhausted."""

    def __init__(self, path):
        p = Path(path)
        if not p.is_file():
            raise ValueError(f'sensor stream file missing: {path}')
        self.rows = [json.loads(line) for line in
                     p.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not self.rows:
            raise ValueError(f'sensor stream file is empty: {path}')
        self._index = 0

    def next(self):
        if self._index >= len(self.rows):
            return None
        row = self.rows[self._index]
        self._index += 1
        return row


LIVE_SCHEME = 'live://'


def _monotonic():
    """The one clock the coordinator trusts for zero and feedback freshness.

    It is a module attribute so a replay harness can substitute a fixture clock;
    production runs always use ``time.monotonic``.
    """
    return time.monotonic()


def is_replay_path(value):
    """True for a recorded file path; a ``live://`` producer is not a replay."""
    if not isinstance(value, str) or not value.strip():
        return False
    return not value.startswith(LIVE_SCHEME)


ROS2_SCAN_SCHEME = 'ros2://'


def _probe_scan_producer(producer):
    """Report whether a live 360-degree scan producer is actually wired."""
    if producer is None:
        return {'available': False, 'source': None,
                'reason': ('no live 360-degree scan producer is wired into this '
                           'entrypoint; pass --scan ros2:///scan, or a JSONL recording '
                           '(a recording is replay evidence only, never motion authority)')}
    status = getattr(producer, 'availability', None)
    if isinstance(status, dict):
        return {'available': bool(status.get('available')),
                'source': status.get('source'),
                'reason': str(status.get('reason') or 'no reason reported')}
    return {'available': True, 'source': 'injected',
            'reason': 'injected scan producer'}


def _probe_wheel_feedback(link, *, diag_timeout_s, poll_s, clock, sleep, refresh):
    """Probe the flashed firmware for read-only measured wheel speeds.

    build5 answers a $C26DIAG query with ``rt_mmps`` sampled from the real
    quadrature encoders, so wheel telemetry is proven from the protocol itself
    instead of being assumed absent. Without a controller the answer stays a
    fail-closed False.
    """
    if link is None:
        return {'available': False, 'build': None, 'source': None,
                'reason': ('no controller link attached: live wheel telemetry needs the '
                           'verified /dev/serial/by-id controller port')}
    if not hasattr(link, 'request_diag') or not hasattr(link, 'wheel_feedback'):
        return {'available': False, 'build': None, 'source': None,
                'reason': 'the attached link does not expose $C26DIAG read-only telemetry'}
    try:
        accepted = link.request_diag()
    except Exception as exc:  # noqa: BLE001 - a dead transport is not telemetry
        return {'available': False, 'build': None, 'source': None,
                'reason': f'$C26DIAG query failed: {exc}'}
    if accepted is False:
        return {'available': False, 'build': None, 'source': None,
                'reason': 'the controller transport refused the $C26DIAG query'}
    deadline = float(clock()) + float(diag_timeout_s)
    while True:
        refresh()
        snapshot = link.latest_diag()
        if isinstance(snapshot, dict) and isinstance(snapshot.get('rt_mps'), list):
            build = str(snapshot.get('build') or '')
            if not build.startswith('c26-'):
                return {'available': False, 'build': build or None, 'source': None,
                        'reason': (f'unrecognised firmware build {build!r}: measured wheel '
                                   'telemetry needs the flashed build5 or newer')}
            return {'available': True, 'build': build, 'source': 'c26diag',
                    'reason': f'$C26DIAG build={build} reports measured wheel speeds'}
        if float(clock()) >= deadline:
            return {'available': False, 'build': None, 'source': None,
                    'reason': (f'controller did not answer $C26DIAG within {diag_timeout_s}s; '
                               'measured wheel telemetry needs the flashed build5 or newer')}
        sleep(poll_s)


def live_producer_availability(*, link=None, scan_producer=None,
                               diag_timeout_s=1.0, poll_s=0.02,
                               clock=None, sleep=None, refresh=None):
    """Capability probe for the two live safety-gate producers.

    Unlike the previous hardcoded table this asks the hardware what it can do:
    wheel telemetry is confirmed by a real read-only $C26DIAG exchange, and the
    scan gate by the producer that is actually wired. Every unknown stays False.
    """
    clock = clock or _monotonic
    sleep = sleep or time.sleep
    refresh = refresh or (lambda: None)
    if type(diag_timeout_s) not in (int, float) or not diag_timeout_s > 0:
        raise ValueError('diag_timeout_s must be a positive number of seconds')
    if type(poll_s) not in (int, float) or not poll_s > 0:
        raise ValueError('poll_s must be a positive number of seconds')
    return {
        'scan': _probe_scan_producer(scan_producer),
        'wheel_feedback': _probe_wheel_feedback(
            link, diag_timeout_s=float(diag_timeout_s), poll_s=float(poll_s),
            clock=clock, sleep=sleep, refresh=refresh),
    }


def _availability_for(link, scan_producer):
    """Call the capability probe, tolerating a legacy zero-argument double.

    Older entry-point tests replace live_producer_availability with a bare lambda
    returning a fixed table. The real probe is keyword-only, so dispatch on the
    callable's own signature instead of guessing.
    """
    import inspect
    try:
        parameters = inspect.signature(live_producer_availability).parameters
    except (TypeError, ValueError):
        return live_producer_availability()
    accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD
                         for p in parameters.values())
    if accepts_kwargs or 'link' in parameters:
        return live_producer_availability(link=link, scan_producer=scan_producer)
    return live_producer_availability()


def _reject_replay_gate(name, value):
    """A safety gate needs a live producer; a recorded file is not authority."""
    if value is None:
        raise SystemExit(f'refusing --armed without {name}: the safety gate must be active')
    if is_replay_path(value):
        raise SystemExit(
            f'refusing --armed with a replay file for {name}: a JSONL recording is '
            f'replay evidence, not a live producer')


def _require_live_producer(name, value, availability):
    """A gate needs a live producer; a replayed file may not authorize motion."""
    _reject_replay_gate(name, value)
    if not availability[name]['available']:
        raise SystemExit(
            f'refusing --armed: {name} has no verified live producer '
            f"({availability[name]['reason']})")


def _make_live_scan_producer(spec):
    """Build a real ROS 2 /scan producer, or None when the spec is a recording."""
    if not isinstance(spec, str) or not spec.startswith(ROS2_SCAN_SCHEME):
        return None
    from .live_producers import Ros2ScanProducer
    topic = spec[len(ROS2_SCAN_SCHEME):] or '/scan'
    if not topic.startswith('/'):
        topic = '/' + topic
    return Ros2ScanProducer(topic=topic)


def _make_scan_stream(spec):
    """Build the live ROS 2 scan producer or a recorded JSONL replay source."""
    if spec is None:
        return None
    if isinstance(spec, str) and spec.startswith(ROS2_SCAN_SCHEME):
        from .live_producers import Ros2ScanProducer
        topic = spec[len(ROS2_SCAN_SCHEME):] or '/scan'
        if not topic.startswith('/'):
            topic = '/' + topic
        return Ros2ScanProducer(topic=topic)
    return JsonlSource(spec)


def _make_feedback_stream(spec, link):
    """Build the live $C26DIAG wheel producer or a recorded JSONL replay source."""
    if spec is None:
        return None
    live_link = (link is not None and hasattr(link, 'request_diag')
                 and hasattr(link, 'wheel_feedback'))
    if isinstance(spec, str) and spec.startswith(LIVE_SCHEME) and live_link:
        # Only a link that actually speaks $C26DIAG can produce live wheel
        # telemetry; anything else stays a recorded stream the caller supplied.
        from .live_producers import DiagWheelFeedbackProducer
        return DiagWheelFeedbackProducer(link)
    return JsonlSource(spec)


def run(args):
    config = load_config(args.config)
    if args.color:
        payload = config.as_dict()
        payload['color'] = args.color
        config = parse_config(payload, source_path=config.source_path)

    armed = _guard_arming(args, config)

    # Armed runs must carry both safety gates before any transport is opened.
    if armed:
        if not args.obstacle_guard:
            raise SystemExit('refusing --armed without an active obstacle guard')
        if not args.require_stillstand:
            raise SystemExit('refusing --armed without an active stillstand gate')

    if args.obstacle_guard and not args.scan:
        raise SystemExit('refusing --obstacle-guard without --scan <jsonl>')
    if args.require_stillstand and not args.feedback:
        raise SystemExit('refusing --require-stillstand without --feedback <jsonl>')
    if args.move_arm_cruise and not args.dry_run and not args.arm_feedback:
        raise SystemExit('refusing --move-arm-cruise --armed without --arm-feedback: '
                         'a fixed delay does not prove the pose')

    # Validate every replay file before any heavy or stateful setup.
    for flag, value in (('--scan', args.scan if args.obstacle_guard else None),
                        ('--feedback', args.feedback if args.require_stillstand else None),
                        ('--arm-feedback', args.arm_feedback)):
        if value is not None and is_replay_path(value) and not Path(value).is_file():
            raise SystemExit(f'{flag} file not found: {value}')

    live_scan = _make_live_scan_producer(args.scan) if args.obstacle_guard else None
    if armed:
        # A recording can never authorise motion, and this refusal must not depend
        # on whether a controller happens to be plugged into this host.
        _reject_replay_gate('scan', args.scan)
        _reject_replay_gate('wheel_feedback', args.feedback)
    link = None
    if armed:
        try:
            link = _make_link(args.port)
        except SystemExit:
            raise
        except Exception as exc:  # noqa: BLE001 - an unopenable port is a refusal
            raise SystemExit(
                'refusing --armed: the verified controller port could not be '
                f'opened ({exc})') from None
    scan_stream = None
    try:
        if armed:
            # A producer only counts as live when this machine can prove it: the
            # flashed build5 firmware answers $C26DIAG with measured wheel speeds,
            # and a ROS 2 /scan subscription is actually wired. Unknown stays False.
            availability = _availability_for(link, live_scan)
            _require_live_producer('scan', args.scan, availability)
            _require_live_producer('wheel_feedback', args.feedback, availability)
        scan_stream = live_scan or (
            _make_scan_stream(args.scan) if args.obstacle_guard else None)
    except BaseException:
        if link is not None:
            link.close()
        raise
    dm_cfg = DualModeConfig(
        enable_search_spin=bool(args.enable_search_spin),
        search_omega=args.search_omega,
        search_timeout_s=args.search_timeout,
        y_switch_thresh=args.y_switch_thresh,
    )

    search_det = DetectorBridge(OnnxSearchDetector.from_config(args.search_runtime))
    frozen_grasp = load_detector(args.grasp_runtime)
    fixed = not args.legacy_dual_mode
    if fixed:
        # Near boxes come from the frozen model on a canonical 320x240 frame and
        # are already in servo space: no second scaling is applied.
        grasp_det = DetectorBridge(FixedVgaNearDetector(frozen_grasp))
        source = FixedVgaFrameSource(base=args.base_url,
                                     expected_rotation=config.rotation_degrees)
    else:
        grasp_det = DetectorBridge(frozen_grasp)
        source = DualModePiFrameSource(base=args.base_url,
                                       expected_rotation=config.rotation_degrees)
    trace = TraceWriter(Path(args.log_dir) / 'trace.jsonl') if args.log_dir else None

    guard = ObstacleGuard(min_clearance_m=config.min_lidar_m) if args.obstacle_guard else None
    stop_confirm = StopConfirm(required_samples=args.stillstand_samples) \
        if args.require_stillstand else None
    # The final L-phase standstill is proven independently of the braking gate.
    final_stop_gate = PostZeroStopGate(required_samples=args.stillstand_samples) \
        if args.require_stillstand else None
    feedback_stream = _make_feedback_stream(args.feedback, link) if args.require_stillstand else None
    arm_feedback_stream = JsonlSource(args.arm_feedback) if args.arm_feedback else None

    coord = DualModeCoordinator(
        config, dm_cfg, link, motion_enabled=armed,
        switch_mode=None if fixed else source.set_mode, emit=trace,
        guard=guard, stop_confirm=stop_confirm,
        require_stop_confirmation=bool(args.require_stillstand),
        final_stop_gate=final_stop_gate, clock=_monotonic,
        fixed_source=fixed,
    )

    processed = 0
    try:
        if armed and link is not None:
            _wait_for_arm(link)
            if args.move_arm_cruise:
                verifier = PoseVerifier(config, tolerance_pwm=args.arm_tolerance_pwm)
                try:
                    command_and_verify_cruise(
                        link, config, verifier, motion_enabled=True,
                        duration_ms=1000, feedback_stream=arm_feedback_stream.next,
                        timeout_s=args.arm_timeout)
                except ValueError as exc:
                    coord._latch('arm_pose_unverified')
                    coord._emit_row('FAULT_STOP', 'arm_pose_unverified', 0.0)
                    raise SystemExit(str(exc)) from None
        if not fixed:
            # Only the legacy switchable path requests the initial high-res mode.
            source.set_mode('H')
        while args.max_frames is None or processed < args.max_frames:
            started = _monotonic()
            if armed and link is not None and not getattr(link, 'armed', False):
                coord._latch('link_disarmed')
                coord._emit_row('FAULT_STOP', 'link_disarmed', started)
                break
            try:
                captured = source.grab()
                if captured is None:
                    # Stream exhausted: end the run without inventing state.
                    break
                mode = captured['mode']
                expected_size = (640, 480) if mode == 'H' else (320, 240)
                rgb = decode_rgb(captured['jpeg'], expected_size=expected_size)
                if coord.phase == 'BRAKE_SWITCH':
                    # The stage handoff is a braking interval, not a detection gap.
                    detections = {'accepted': [], 'rejected': []}
                elif fixed:
                    # Both stages read this same native VGA frame; the near stage
                    # performs its own deterministic canonical resample.
                    if coord.phase == 'GRASP_HIGH_FPS':
                        detections = grasp_det.detect(rgb)
                    else:
                        detections = search_det.detect(rgb)
                elif mode == 'H':
                    detections = search_det.detect(rgb)
                else:
                    detections = grasp_det.detect(rgb)
            except (ValueError, OSError):
                coord._latch('source_error')
                coord._emit_row('FAULT_STOP', 'source_error', started)
                break

            scan = scan_stream.next() if scan_stream is not None else None
            feedback = feedback_stream.next() if feedback_stream is not None else None
            # The zero instant and wheel captures are both stamped by the control
            # loop's monotonic clock. ``received_at`` is when this step observed
            # the sample, so queued/late delivery is visible and cannot be hidden
            # by the sample's own capture time or a source-declared age.
            received_at = _monotonic()
            row = coord.update({
                'captured_at': started,
                'age_s': float(captured.get('age_s', 0.0)),
                'mode': mode,
                'frame_id': captured.get('frame_id'),
                'detections': detections,
            }, scan=scan, feedback=feedback, received_at=received_at)
            processed += 1
            if row['state'] in ('ARRIVED', 'FAULT_STOP'):
                break
            target_period = 0.2 if coord.phase == 'SEARCH_HIGH_RES' else 0.06
            time.sleep(max(0.0, target_period - (_monotonic() - started)))
    finally:
        if trace is not None:
            trace.close()
        if link is not None:
            link.close()
    return processed, coord


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        processed, coord = run(args)
    except (ValueError, SystemExit) as exc:
        print(json.dumps({'status': 'refused', 'error': str(exc)}), file=sys.stderr)
        return 2
    print(json.dumps({
        'status': 'finished',
        'frames': processed,
        'phase': coord.phase,
        'latched': coord.latched,
        'stop_reason': coord.stop_reason,
        'motion_enabled': coord.motion_enabled,
        'obstacle_guard': coord.guard is not None,
        'stop_confirmation': coord.require_stop_confirmation,
    }, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
