"""Loopback HTTP observation service. Input is already-rotated 320x240 JPEG."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
import re
import time

import numpy as np
from PIL import Image

from .onnx_detection import OnnxCubeDetector


class ObservationStore:
    def __init__(self,detector,clock=time.time,max_age=1.):
        if not math.isfinite(max_age) or not 0<max_age<=2:raise ValueError('bounded freshness required')
        self.detector=detector;self.clock=clock;self.max_age=max_age;self.record=None
        self._clock_watermark=None;self._capture_watermark=None

    def invalidate(self):self.record=None

    def _read_clock(self):
        """Read a finite, session-monotone clock; invalid reads clear the result."""
        try:
            now=float(self.clock())
            if not math.isfinite(now):raise ValueError('clock must be finite')
            if self._clock_watermark is not None and now<self._clock_watermark:
                raise ValueError('clock moved backwards')
        except Exception:
            self.invalidate()
            raise
        self._clock_watermark=now
        return now

    def latest(self):
        if self.record is None:return {'state':'unavailable','accepted':[],'motion_enabled':False}
        try:now=self._read_clock()
        except Exception:return {'state':'unavailable','accepted':[],'motion_enabled':False}
        result=dict(self.record);age=now-result['captured_at']
        result['age_seconds']=age if math.isfinite(age) else None
        result['state']='fresh' if math.isfinite(age) and 0<=age<=self.max_age else 'stale'
        if result['state']!='fresh':result['accepted']=[]
        return result

    def process(self,data,frame_id,captured_at,rotation,source='recorded'):
        self.invalidate()
        try:
            now=self._read_clock();stamp=float(captured_at)
            if not math.isfinite(stamp) or not 0<=now-stamp<=self.max_age:
                raise ValueError('frame timestamp invalid/expired')
            if self._capture_watermark is not None and stamp<self._capture_watermark:
                raise ValueError('frame timestamp moved backwards')
            if rotation!=180 or source not in ['recorded','camera'] or not re.fullmatch(r'[A-Za-z0-9:_-]{1,80}',frame_id):
                raise ValueError('explicit source, frame identity and 180-degree orientation required')
            if not isinstance(data,bytes) or not 0<len(data)<=1048576:raise ValueError('bounded JPEG required')
            with Image.open(io.BytesIO(data)) as image:
                if image.format!='JPEG' or image.size!=(320,240):raise ValueError('320x240 JPEG required')
                rgb=np.asarray(image.convert('RGB'))
            prediction=self.detector.infer(rgb)
        except Exception as error:
            raise ValueError('frame rejected or inference unavailable') from error
        self._capture_watermark=stamp
        self.record=dict(prediction,frame_id=frame_id,captured_at=stamp,source=source,
                         image_base64=base64.b64encode(data).decode('ascii'),rotation_degrees=180,
                         motion_enabled=False)
        return self.latest()


def make_server(store,host='127.0.0.1',port=0):
    if host!='127.0.0.1':raise ValueError('local observation server binds only 127.0.0.1')
    class Handler(BaseHTTPRequestHandler):
        def reply(self,status,result):
            encoded=json.dumps(result,allow_nan=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type','application/json')
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(encoded)))
            self.end_headers();self.wfile.write(encoded)

        def do_GET(self):
            if self.path=='/health':self.reply(200,{'model_sha256':store.detector.sha256,'motion_enabled':False,'state':store.latest()['state']})
            elif self.path=='/latest':self.reply(200,store.latest())
            else:self.reply(404,{'error':'unknown endpoint'})

        def do_POST(self):
            if self.path!='/frame':self.reply(404,{'error':'unknown endpoint'});return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=1048576 or self.headers.get('Content-Type')!='image/jpeg':raise ValueError('JPEG required')
                self.connection.settimeout(3.)
                data=self.rfile.read(size)
                if len(data)!=size:raise ValueError('incomplete frame')
                result=store.process(data,self.headers.get('X-Frame-Id',''),float(self.headers.get('X-Captured-At','nan')),
                                     int(self.headers.get('X-Rotation','0')),self.headers.get('X-Source','recorded'))
                self.reply(200,result)
            except (ValueError,TimeoutError,OSError):
                store.invalidate();self.reply(400,{'state':'unavailable','accepted':[],'motion_enabled':False})

        def log_message(self,format,*args):
            print(json.dumps({'event':'http','method':self.command,'path':self.path,'status':args[1] if len(args)>1 else None}),flush=True)
    return HTTPServer((host,port),Handler)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--port',type=int,default=8100)
    args=parser.parse_args();store=ObservationStore(OnnxCubeDetector.from_config(args.config))
    server=make_server(store,port=args.port)
    print(json.dumps({'event':'ready','address':server.server_address,'motion_enabled':False}),flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
