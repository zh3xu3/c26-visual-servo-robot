"""Portable observation-only detection bundle; file hashes are integrity evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify(root):
    root=Path(root).resolve()
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema')!='c26-offline-detection-bundle-v1':
        raise ValueError('unsupported bundle manifest')
    seen=set()
    for row in manifest['files']:
        relative=Path(row['path']);path=(root/relative).resolve()
        if relative.is_absolute() or '..' in relative.parts or not path.is_relative_to(root) or row['path'] in seen:
            raise ValueError('unsafe manifest path')
        seen.add(row['path'])
        if digest(path)!=row['sha256']:
            raise ValueError('bundle SHA256 mismatch: '+row['path'])
    required={'model.onnx','runtime.json','visual_alignment/onnx_detection.py',
              'visual_alignment/detection_filter.py','visual_alignment/color_baseline.py',
              'visual_alignment/detection_package.py','visual_alignment/__init__.py','run_on_pi.sh'}
    if not required<=seen:raise ValueError('required runtime files missing from manifest')
    config=json.loads((root/'runtime.json').read_text(encoding='utf-8'))
    if config.get('model')!='model.onnx' or config.get('model_sha256')!=digest(root/'model.onnx') or config.get('motion_enabled') is not False:
        raise ValueError('bundle runtime config mismatch')
    return {'verified':True,'files_checked':len(seen),'motion_enabled':False,
            'scope':'declared file integrity; not model acceptance or trusted signature'}


def build(model,output,dataset=None):
    model=Path(model).resolve(strict=True);out=Path(output).resolve();archive=out.with_suffix('.zip')
    if out.exists() or archive.exists():raise FileExistsError(out)
    source=Path(__file__).parent
    samples=[]
    if dataset:
        dataset=Path(dataset).resolve();records=json.loads(dataset.read_text(encoding='utf-8'))['records']
        wanted={3,14,40,79,86,91}
        for row in records:
            if row['id'] not in wanted:continue
            path=(dataset.parent/row['image']).resolve()
            if not path.is_relative_to(dataset.parent):raise ValueError('unsafe sample path')
            if digest(path)!=row['sha256']:raise ValueError('sample SHA mismatch')
            samples.append((row,path))
        if len(samples)!=len(wanted):raise ValueError('expected six recorded sample frames')
    out.mkdir(parents=True,exist_ok=False);(out/'visual_alignment').mkdir()
    shutil.copyfile(model,out/'model.onnx')
    for name in ['onnx_detection.py','detection_filter.py','color_baseline.py','detection_package.py']:
        shutil.copyfile(source/name,out/'visual_alignment'/name)
    (out/'visual_alignment/__init__.py').write_text('"""Offline cube observation runtime."""\n',encoding='utf-8')
    config={'schema':'c26-cube-onnx-cpu-v1','model':'model.onnx','model_sha256':digest(model),
            'classes':['red','blue'],'rotation_degrees':180,'motion_enabled':False,'confidence':.25,'nms_iou':.7}
    (out/'runtime.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    (out/'runtime-requirements.txt').write_text('numpy>=1.26,<3\nPillow>=10\nopencv-python-headless>=4.10,<5\nonnxruntime>=1.20,<2\n',encoding='utf-8')
    (out/'run_on_pi.sh').write_text('#!/bin/sh\nset -eu\ncd "$(dirname "$0")"\nexec python3 -B -m visual_alignment.onnx_detection "$@"\n',encoding='utf-8')
    (out/'run_on_windows.ps1').write_text('Set-Location -LiteralPath $PSScriptRoot\npython -B -m visual_alignment.onnx_detection @args\nexit $LASTEXITCODE\n',encoding='utf-8')
    sample_records=[]
    if samples:
        (out/'samples').mkdir()
        for row,path in samples:
            relative='samples/'+path.name;shutil.copyfile(path,out/relative)
            sample_records.append(dict(row,image=relative))
        (out/'sample-replay.json').write_text(json.dumps({'records':sample_records,'scope':'old development examples, not fresh tests'},ensure_ascii=False,indent=2),encoding='utf-8')
    readme='''# C26 离线目标检测候选包

只观察与回放：模型预测 → 类别内去重 → 反letterbox → 颜色支持过滤。不含串口、关节命令或实时采集服务，不会操作机械臂。

输入为已转正180度的320×240图像；运行时不再旋转。神经输入RGB/255，顶部和底部各40像素填充114，输出经过NMS还原到原画面。绿色框表示颜色支持候选，不能据此闭爪。暗光/遮挡/颜色变化可能导致拒绝，手或其他同色物仍可能误报。

在包目录检查：
`python3 -B -m visual_alignment.detection_package verify --package .`

六张随包旧记录回放（输出选一个尚不存在的目录）：
`sh run_on_pi.sh replay --config runtime.json --dataset sample-replay.json --output ../c26-sample-replay`

单张图像：
`sh run_on_pi.sh frame --config runtime.json --image samples/IMAGE.jpg --output ../frame-result.json`

Windows可直接使用 `python -B -m visual_alignment.onnx_detection` 替代上述sh包装器。图像只读取，结果路径拒绝覆盖已有文件/目录。

依赖仅NumPy/Pillow/OpenCV/ONNX Runtime，无PyTorch/Ultralytics依赖。runtime-requirements.txt列兼容范围；本机测试NumPy1.26.4/Pillow12.2.0/OpenCV4.11.0/ONNX Runtime1.20.1。Pi应先在已有venv检查依赖，包不会联网或自动安装；ARM64环境尚未验收。

本包不是合格实机发布：只在已用于训练/调参的旧数据上离线验证，随包例图也来自该批次。之后先验证Pi延迟和新采集目标/手/空景，保持运动禁用；不要替换现有网页的检测而跳过新数据验收。

manifest.json仅校验声明文件完整性，不提供可信签名或安全动作授权。
'''
    (out/'README.md').write_text(readme,encoding='utf-8')
    files=[{'path':p.relative_to(out).as_posix(),'sha256':digest(p),'size':p.stat().st_size} for p in sorted(out.rglob('*')) if p.is_file()]
    (out/'manifest.json').write_text(json.dumps({'schema':'c26-offline-detection-bundle-v1','motion_enabled':False,'files':files},indent=2),encoding='utf-8')
    verify(out)
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(out.rglob('*')):
            if path.is_file():bundle.write(path,path.relative_to(out).as_posix())
    return archive


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='command',required=True)
    check=sub.add_parser('verify');check.add_argument('--package',required=True)
    pack=sub.add_parser('build');pack.add_argument('--model',required=True);pack.add_argument('--output',required=True);pack.add_argument('--dataset')
    args=parser.parse_args()
    if args.command=='verify':print(json.dumps(verify(args.package)))
    else:print(build(args.model,args.output,args.dataset))


if __name__=='__main__':main()
