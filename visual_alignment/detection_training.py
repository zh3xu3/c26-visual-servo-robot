"""Reviewed single-cube box data adapter. No arm or camera transport."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil

from PIL import Image


def prepare(root, output, *, allow_draft_validation=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    source = root / 'reviewed-annotations.json'
    split_source = root / 'split-proposal.json'
    document = json.loads(source.read_text(encoding='utf-8'))
    split = json.loads(split_source.read_text(encoding='utf-8'))
    records = document['records']
    by_id = {r['id']: r for r in records}
    if len(by_id) != len(records):
        raise ValueError('duplicate frame id')
    ids = {'train': split['train_candidate_ids'], 'val': split['validation_candidate_ids']}
    if any(len(set(v)) != len(v) for v in ids.values()) or set(ids['train']) & set(ids['val']):
        raise ValueError('split frame overlap')
    sessions, groups, hashes = {}, {}, {}
    prepared = []
    draft = False
    for role, frame_ids in ids.items():
        for frame_id in frame_ids:
            r = by_id[frame_id]
            for key, mapping in [('session_id', sessions), ('split_group', groups)]:
                value = r[key]
                if value in mapping and mapping[value] != role:
                    raise ValueError('session or condition group crosses splits')
                mapping[value] = role
            if r['proposed_status'] == 'ambiguous':
                continue
            if r['proposed_status'] not in ('present', 'absent'):
                raise ValueError('explicit present/absent/ambiguous status required')
            if r.get('annotation_verified') is not True:
                if role == 'train':
                    raise ValueError('training annotation must be approved')
                if not allow_draft_validation:
                    raise ValueError('draft validation requires explicit opt-in')
                draft = True
            relative = Path(r['image'])
            image = (root / relative).resolve()
            if relative.is_absolute() or '..' in relative.parts or not image.is_relative_to(root):
                raise ValueError('unsafe image path')
            data = image.read_bytes()
            if hashlib.sha256(data).hexdigest() != r['sha256']:
                raise ValueError('image SHA256 mismatch')
            if r['sha256'] in hashes and hashes[r['sha256']] != role:
                raise ValueError('identical image crosses splits')
            hashes[r['sha256']] = role
            with Image.open(image) as decoded:
                if decoded.size != (320, 240) or r.get('rotation_degrees') != 180:
                    raise ValueError('expected rotated 320x240 image')
                decoded.verify()
            label = ''
            if r['proposed_status'] == 'present':
                box = r.get('target_bbox_xywh')
                if (not isinstance(box, list) or len(box) != 4 or
                    any(type(v) not in (float, int) or not math.isfinite(v) for v in box)):
                    raise ValueError('finite box required')
                x, y, w, h = box
                if not (0 <= x < x+w <= 320 and 0 <= y < y+h <= 240):
                    raise ValueError('box outside image')
                if r.get('proposed_color') not in ('red', 'blue'):
                    raise ValueError('explicit box color required')
                category = 0 if r['proposed_color'] == 'red' else 1
                label = f'{category} {(x+w/2)/320:.8f} {(y+h/2)/240:.8f} {w/320:.8f} {h/240:.8f}\n'
            elif r.get('target_bbox_xywh') is not None:
                raise ValueError('absent frame cannot have box')
            prepared.append((role, r, image, label))
    counts = {role: sum(p[0] == role for p in prepared) for role in ids}
    if not all(counts.values()):
        raise ValueError('nonempty training and validation splits required')
    output.mkdir(parents=True, exist_ok=False)
    for role in ids:
        (output / 'images' / role).mkdir(parents=True)
        (output / 'labels' / role).mkdir(parents=True)
    rows = []
    for role, r, image, label in prepared:
        shutil.copyfile(image, output / 'images' / role / f'{r["id"]}.jpg')
        (output / 'labels' / role / f'{r["id"]}.txt').write_text(label, encoding='utf-8')
        rows.append(dict(r, exported_split=role))
    config = {'path': output.as_posix(), 'train': 'images/train', 'val': 'images/val',
              'names': {0: 'red_cube', 1: 'blue_cube'}}
    (output / 'dataset.yaml').write_text(json.dumps(config, indent=2), encoding='utf-8')
    report = {'train_images': counts['train'], 'validation_images': counts['val'],
              'validation_contains_draft_labels': draft, 'independent_test_available': False,
              'hardware_io': False, 'source_annotations_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'source_split_sha256': hashlib.sha256(split_source.read_bytes()).hexdigest(),
              'source_root': str(root), 'exported_records': rows}
    (output / 'provenance.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--allow-draft-validation', action='store_true')
    args = parser.parse_args()
    report = prepare(args.dataset, args.output, allow_draft_validation=args.allow_draft_validation)
    print(json.dumps({k:v for k,v in report.items() if k != 'exported_records'}))


if __name__ == '__main__':
    main()
