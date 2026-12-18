import hashlib
import importlib
import json
from pathlib import Path

import pytest
from PIL import Image


def api():
    assert importlib.util.find_spec('visual_alignment.detection_training'), 'box training adapter missing'
    return importlib.import_module('visual_alignment.detection_training')


def corpus(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    rows = []
    for i in range(4):
        image = root / f'{i}.jpg'
        Image.new('RGB', (320, 240), (30+i*50, 60, 90)).save(image)
        rows.append({'id':i, 'image':image.name, 'sha256':hashlib.sha256(image.read_bytes()).hexdigest(),
                     'session_id':'a' if i < 2 else 'b', 'split_group':'light' if i < 2 else 'dark',
                     'rotation_degrees':180, 'proposed_status':'present' if i%2==0 else 'absent',
                     'proposed_color':'blue' if i%2==0 else None,
                     'target_bbox_xywh':[80,60,80,60] if i%2==0 else None, 'annotation_verified':True})
    (root/'reviewed-annotations.json').write_text(json.dumps({'records':rows}))
    (root/'split-proposal.json').write_text(json.dumps({'train_candidate_ids':[0,1], 'validation_candidate_ids':[2,3], 'test_ids':[]}))
    return root, rows


def change(root, rows):
    (root/'reviewed-annotations.json').write_text(json.dumps({'records':rows}))


def test_export_normalized_boxes_and_empty_negative_labels(tmp_path):
    root, _ = corpus(tmp_path)
    out = tmp_path/'export'
    report = api().prepare(root, out)
    assert report['train_images']==2 and report['validation_images']==2
    assert (out/'labels/train/0.txt').read_text().strip() == '1 0.37500000 0.37500000 0.25000000 0.25000000'
    assert (out/'labels/train/1.txt').read_text() == ''
    assert report['hardware_io'] is False


def test_unapproved_training_labels_refused(tmp_path):
    root, rows = corpus(tmp_path); rows[0]['annotation_verified']=False; change(root,rows)
    with pytest.raises(ValueError, match='training.*approved'):
        api().prepare(root,tmp_path/'export',allow_draft_validation=True)


def test_draft_validation_requires_explicit_flag(tmp_path):
    root, rows = corpus(tmp_path); rows[2]['annotation_verified']=False; change(root,rows)
    with pytest.raises(ValueError, match='validation'):
        api().prepare(root,tmp_path/'denied')
    result = api().prepare(root,tmp_path/'allowed',allow_draft_validation=True)
    assert result['validation_contains_draft_labels'] is True


@pytest.mark.parametrize('box', [[300,10,40,50],[10,10,-1,40],[10,10,float('nan'),40]])
def test_invalid_box_refused(tmp_path,box):
    root, rows = corpus(tmp_path);rows[0]['target_bbox_xywh']=box;change(root,rows)
    with pytest.raises(ValueError,match='box'):
        api().prepare(root,tmp_path/'export')


def test_hash_mismatch_refused(tmp_path):
    root, rows = corpus(tmp_path);rows[0]['sha256']='0'*64;change(root,rows)
    with pytest.raises(ValueError,match='SHA'):
        api().prepare(root,tmp_path/'export')


def test_same_session_cannot_cross_splits(tmp_path):
    root, rows = corpus(tmp_path);rows[2]['session_id']='a';change(root,rows)
    with pytest.raises(ValueError,match='session'):
        api().prepare(root,tmp_path/'export')


def test_path_escape_refused(tmp_path):
    root, rows = corpus(tmp_path);rows[0]['image']='../outside.jpg';change(root,rows)
    with pytest.raises(ValueError,match='path'):
        api().prepare(root,tmp_path/'export')


def test_existing_export_not_overwritten(tmp_path):
    root,_ = corpus(tmp_path);out=tmp_path/'export';out.mkdir()
    with pytest.raises(FileExistsError):
        api().prepare(root,out)
