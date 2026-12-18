"""Bounded JPEG sequence recording; labels are operator context, not ground truth."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import secrets
import threading
import time


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


class SessionRecorder:
    def __init__(self, root, source, save_sample, snapshot):
        self.root = Path(root)
        self.source, self.save_sample, self.snapshot = source, save_sample, snapshot
        self.lock = threading.Lock()
        self.event = threading.Event()
        self.thread = None
        self.state = {'active': False, 'session_id': None, 'clip_id': None, 'saved_count': 0,
                      'reason': 'idle', 'error': None}

    def status(self):
        with self.lock:
            return dict(self.state)

    def new_session(self, conditions):
        if not isinstance(conditions, str) or not 1 <= len(conditions.strip()) <= 200:
            raise ValueError('session conditions required, maximum 200 characters')
        with self.lock:
            if self.state['active']:
                raise ValueError('capture active; stop before changing session')
            session_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + secrets.token_hex(4)
            directory = self.root / session_id
            directory.mkdir(parents=True, exist_ok=False)
            metadata = {'session_id': session_id, 'conditions': conditions.strip(), 'created_utc': utc_now(),
                        'rotation_degrees': 180, 'image_size': [320, 240],
                        'independent_session_verified': False, 'annotation_verified': False}
            write_json(directory / 'session.json', metadata)
            self.state = dict(metadata, active=False, clip_id=None, saved_count=0, reason='idle', error=None)
            return dict(self.state)

    def start(self, label, duration_s=10, interval_s=.5):
        if not isinstance(label, str) or not 1 <= len(label.strip()) <= 100:
            raise ValueError('operator scene label required')
        for value, lo, hi in [(duration_s, .5, 60), (interval_s, .1, 5)]:
            if type(value) not in (int, float) or not lo <= value <= hi:
                raise ValueError('duration .5..60 seconds; interval .1..5 seconds required')
        with self.lock:
            if self.state['active']:
                raise ValueError('capture already active')
            if not self.state['session_id']:
                raise ValueError('create a session first')
            clip_id = 'clip_' + datetime.now(timezone.utc).strftime('%H%M%S') + '_' + secrets.token_hex(4)
            directory = self.root / self.state['session_id'] / clip_id
            directory.mkdir(exist_ok=False)
            self.state.update(active=True, clip_id=clip_id, label=label.strip(),
                              duration_s=duration_s, interval_s=interval_s, started_utc=utc_now(),
                              ended_utc=None, saved_count=0, duplicate_count=0,
                              reason='recording', error=None, output_dir=str(directory))
            write_json(directory / 'clip.json', self.state)
            self.event = threading.Event()
            self.thread = threading.Thread(target=self._capture, args=(directory,), daemon=True)
            self.thread.start()
            return dict(self.state)

    def _capture(self, directory):
        started = time.monotonic()
        previous_hash = None
        reason, error = 'duration_complete', None
        try:
            while not self.event.is_set():
                state = self.status()
                if time.monotonic() - started >= state['duration_s']:
                    break
                request_started = time.monotonic()
                jpeg, age = self.source()
                age += time.monotonic() - request_started
                if self.event.is_set():
                    break
                if time.monotonic() - started >= state['duration_s']:
                    break
                fingerprint = hashlib.sha256(jpeg).hexdigest()
                metadata = dict(self.snapshot(), session_id=state['session_id'], clip_id=state['clip_id'],
                                frame_index=state['saved_count'], captured_utc=utc_now(),
                                elapsed_s=time.monotonic() - started, annotation_verified=False,
                                duplicate_previous_jpeg=fingerprint == previous_hash)
                self.save_sample(directory, jpeg, metadata, age, state['label'])
                with self.lock:
                    self.state['saved_count'] += 1
                    self.state['duplicate_count'] += int(fingerprint == previous_hash)
                previous_hash = fingerprint
                self.event.wait(max(0, state['interval_s'] - (time.monotonic() - request_started)))
            if self.event.is_set():
                reason = 'operator_stop'
        except Exception as exc:
            reason, error = 'capture_error', str(exc)
        finally:
            with self.lock:
                self.state.update(reason=reason, error=error, ended_utc=utc_now())
                try:
                    write_json(directory / 'clip.json', dict(self.state, active=False))
                except Exception as exc:
                    self.state.update(reason='capture_error', error='metadata write failed: ' + str(exc))
                self.state['active'] = False

    def stop(self):
        with self.lock:
            self.event.set()
            thread = self.thread
        if thread:
            thread.join(timeout=8)
        return self.status()
