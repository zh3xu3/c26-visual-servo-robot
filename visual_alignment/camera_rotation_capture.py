"""180-degree capture adapter for an existing read-only OpenMV HTTP server.

It transforms frames before both preview and saving, never opens a serial port.
Downstream inference must consume these saved frames or this adapter's /frame.
"""
import argparse
import importlib.util
import io
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen
from urllib.parse import urlparse

from PIL import Image


def rotate_jpeg(payload):
    with Image.open(io.BytesIO(payload)) as image:
        rotated = image.convert('RGB').transpose(Image.Transpose.ROTATE_180)
        buffer = io.BytesIO()
        rotated.save(buffer, format='JPEG', quality=95)
        return buffer.getvalue()


class RotatedHTTPReader:
    def __init__(self, source):
        parsed = urlparse(source)
        if parsed.scheme != 'http' or parsed.hostname != '127.0.0.1':
            raise ValueError('source must be an existing loopback HTTP camera service')
        self.source = source.rstrip('/')

    def read_frame(self):
        time.sleep(.04)
        with urlopen(self.source + '/status', timeout=3) as response:
            status = json.load(response)
        age = status.get('last_frame_age_s')
        if not isinstance(age, (int, float)) or not 0 <= age <= 1 or status.get('last_error'):
            raise ValueError('source camera is stale or disconnected')
        with urlopen(self.source + '/frame', timeout=3) as response:
            return rotate_jpeg(response.read())

    def close(self):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-server', required=True)
    parser.add_argument('--source', default='http://127.0.0.1:8091')
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--port', type=int, default=8092)
    args = parser.parse_args(argv)
    spec = importlib.util.spec_from_file_location('c26_existing_capture', args.base_server)
    base = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = base
    spec.loader.exec_module(base)
    base.OpenMVReader = RotatedHTTPReader

    class RotatedCaptureApp(base.CalibrationCaptureApp):
        def status(self):
            return dict(super().status(), rotation_degrees=180,
                        frame_orientation='rotated_180', source_url=args.source,
                        hardware_motion_enabled=False)

        def _html(self):
            return super()._html().replace('OpenMV 相机标定采集',
                                          'OpenMV 转正采集（180°）')

    output = Path(args.output_dir).expanduser()
    output.mkdir(parents=True, exist_ok=True)
    metadata = {'rotation_degrees': 180, 'frame_orientation': 'rotated_180',
                'source_url': args.source, 'pixel_mapping': 'u_new=W-1-u_raw; v_new=H-1-v_raw',
                'model_input': 'use rotated JPEGs or this server /frame; do not rotate twice',
                'calibration': 'raw calibration is not directly applicable to rotated pixel coordinates',
                'hardware_motion_enabled': False}
    with (output / 'orientation.json').open('x', encoding='utf-8') as stream:
        json.dump(metadata, stream, indent=2)
    app = RotatedCaptureApp(args.source, output, args.port)
    app.start()


if __name__ == '__main__':
    main()
