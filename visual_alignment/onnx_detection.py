"""CPU-only ONNX cube detection, color support and recorded-frame replay."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from .detection_filter import filter_detections


def preprocess(rgb):
    if not isinstance(rgb,np.ndarray) or rgb.shape!=(240,320,3) or rgb.dtype!=np.uint8:
        raise ValueError('expected rotated 320x240 uint8 RGB')
    canvas=np.full((320,320,3),114,dtype=np.uint8)
    canvas[40:280]=rgb
    return np.ascontiguousarray(canvas.transpose(2,0,1)[None],dtype=np.float32)/255


def box_iou(a,b):
    x,y,w,h=a;u,v,p,q=b
    intersection=max(0,min(x+w,u+p)-max(x,u))*max(0,min(y+h,v+q)-max(y,v))
    return intersection/(w*h+p*q-intersection) if intersection else 0.


def decode(output,confidence=.25,nms_iou=.7):
    if not 0<confidence<1 or not 0<nms_iou<1:
        raise ValueError('valid confidence/NMS thresholds required')
    if (not isinstance(output,np.ndarray) or output.shape!=(1,6,2100) or
        not np.isfinite(output).all()):
        raise ValueError('finite 1x6x2100 model output required')
    values=output[0].T
    if np.any(values[:,4:]<0) or np.any(values[:,4:]>1):
        raise ValueError('class probabilities outside [0,1]')
    classes=values[:,4:].argmax(axis=1)
    scores=values[np.arange(len(values)),classes+4]
    order=np.argsort(-scores,kind='stable')
    kept=[]
    for index in order:
        if scores[index]<confidence:
            break
        cx,cy,w,h=map(float,values[index,:4])
        if w<=0 or h<=0:
            continue
        x1=max(0.,min(320.,cx-w/2));x2=max(0.,min(320.,cx+w/2))
        y1=max(0.,min(240.,cy-h/2-40));y2=max(0.,min(240.,cy+h/2-40))
        if x2<=x1 or y2<=y1:
            continue
        color='red' if classes[index]==0 else 'blue'
        box=[x1,y1,x2-x1,y2-y1]
        if any(r['color']==color and box_iou(box,r['box_xywh'])>nms_iou for r in kept):
            continue
        kept.append({'color':color,'box_xywh':box,'confidence':float(scores[index])})
        if len(kept)==300:
            break
    return kept


class OnnxCubeDetector:
    def __init__(self,model,sha256,confidence=.25,nms_iou=.7):
        model=Path(model)
        if hashlib.sha256(model.read_bytes()).hexdigest()!=sha256:
            raise ValueError('model SHA256 mismatch')
        if not 0<confidence<1 or not 0<nms_iou<1:
            raise ValueError('invalid detection thresholds')
        import onnxruntime as ort
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        started=time.perf_counter()
        self.session=ort.InferenceSession(str(model),sess_options=options,providers=['CPUExecutionProvider'])
        self.load_ms=(time.perf_counter()-started)*1000
        inputs,outputs=self.session.get_inputs(),self.session.get_outputs()
        if (len(inputs)!=1 or inputs[0].shape!=[1,3,320,320] or inputs[0].type!='tensor(float)' or
            len(outputs)!=1 or outputs[0].shape!=[1,6,2100]):
            raise ValueError('incompatible ONNX model shapes/types')
        self.input_name=inputs[0].name
        self.confidence,self.nms_iou=confidence,nms_iou
        self.sha256=sha256

    @classmethod
    def from_config(cls,path):
        path=Path(path).resolve()
        config=json.loads(path.read_text(encoding='utf-8'))
        if (config.get('schema')!='c26-cube-onnx-cpu-v1' or config.get('classes')!=['red','blue'] or
            config.get('rotation_degrees')!=180 or config.get('motion_enabled') is not False):
            raise ValueError('explicit observation-only rotated cube config required')
        model=(path.parent/config['model']).resolve()
        if not model.is_relative_to(path.parent):
            raise ValueError('model path escapes config directory')
        return cls(model,config['model_sha256'],config['confidence'],config['nms_iou'])

    def infer(self,rgb):
        started=time.perf_counter()
        output=self.session.run(None,{self.input_name:preprocess(rgb)})[0]
        predictions=decode(output,self.confidence,self.nms_iou)
        result=filter_detections(rgb,predictions)
        result.update(raw_detections=predictions,latency_ms=(time.perf_counter()-started)*1000,
                      model_sha256=self.sha256,rotation_degrees=180)
        return result


def replay(config,dataset,output):
    dataset=Path(dataset).resolve();root=dataset.parent
    rows=json.loads(dataset.read_text(encoding='utf-8'))['records']
    out=Path(output)
    if out.exists():raise FileExistsError(out)
    detector=OnnxCubeDetector.from_config(config)
    validated=[]
    for row in rows:
        path=(root/row['image']).resolve()
        if not path.is_relative_to(root):raise ValueError('image path escapes dataset')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('image SHA mismatch')
        if row.get('rotation_degrees')!=180:raise ValueError('image orientation unverified')
        with Image.open(path) as image:rgb=np.asarray(image.convert('RGB'))
        preprocess(rgb)
        validated.append((row,rgb))
    if not validated:raise ValueError('nonempty replay required')
    out.mkdir(parents=True,exist_ok=False)
    detector.infer(np.zeros((240,320,3),dtype=np.uint8))
    records=[];sheets=[]
    for i,(row,rgb) in enumerate(validated):
        result=detector.infer(rgb)
        records.append(dict(row,inference=result))
        if i%20==0:sheets.append(Image.new('RGB',(1280,1350),'#202830'))
        image=Image.fromarray(rgb);draw=ImageDraw.Draw(image)
        for key,color in [('rejected','#efab75'),('accepted','#70efb0')]:
            for item in result[key]:
                x,y,w,h=item['box_xywh'];draw.rectangle((x,y,x+w-1,y+h-1),outline=color,width=2)
        px=i%4*320;py=(i%20)//4*270;sheets[-1].paste(image,(px,py))
        draw=ImageDraw.Draw(sheets[-1]);draw.text((px+4,py+244),f'ID {row["id"]} kept {len(result["accepted"])} reject {len(result["rejected"])}',fill='white')
    times=[r['inference']['latency_ms'] for r in records]
    report={'scope':'recorded images; trained/tuned source reuse, not independent qualification',
            'image_count':len(records),'model_load_ms':detector.load_ms,'cpu_threads':2,
            'latency_ms':{'median':float(np.median(times)),'p95':float(np.percentile(times,95)),'max':max(times)},
            'latency_scope':'warm CPU preprocess+inference+NMS+filter, excludes file decoding/IO; not Pi measurement',
            'motion_enabled':False,'model_sha256':detector.sha256,'records':records}
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    for i,sheet in enumerate(sheets):sheet.save(out/f'preview-{i+1}.jpg')
    print(json.dumps({k:v for k,v in report.items() if k!='records'}))
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    run=sub.add_parser('replay');run.add_argument('--config',required=True);run.add_argument('--dataset',required=True);run.add_argument('--output',required=True)
    frame=sub.add_parser('frame');frame.add_argument('--config',required=True);frame.add_argument('--image',required=True);frame.add_argument('--output',required=True)
    args=parser.parse_args()
    if args.command=='replay':replay(args.config,args.dataset,args.output)
    else:
        detector=OnnxCubeDetector.from_config(args.config)
        with Image.open(args.image) as image:rgb=np.asarray(image.convert('RGB'))
        result=detector.infer(rgb)
        with Path(args.output).open('x',encoding='utf-8') as stream:json.dump(result,stream,ensure_ascii=False,indent=2)
        print(json.dumps({k:v for k,v in result.items() if k not in ['raw_detections','accepted','rejected']}))


if __name__=='__main__':main()
