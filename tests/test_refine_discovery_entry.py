"""Regression tests for the normal refinement CLI's observation-source routing."""
import json
import sys
from pathlib import Path
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import refine_rgb_conflicts as refine
from discover_scene_objects import PROMPT

def write(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj))

def archive(path, scene, labels=None):
    labels = labels or ['screen', 'computer monitor', 'curtain', 'chair']
    sha = refine.hashlib.sha256(b'archived').hexdigest()
    cap = {'scene':scene,'model':'qwen3vl_2b_nf4','prompt':PROMPT,'samples':[
        {'frame_id':f,'rgb_sha256':sha,'response':', '.join(labels),'terms':labels} for f in [42,43]]}
    write(path/'captions.json',cap)
    write(path/'detections.json',{'scene':scene,'caption_sha256':refine.digest(path/'captions.json'),'frames':[]})
    return path

def sample(tmp):
    native=tmp/'room/results'
    write(native/'PREDICTIONS_SEALED.json',{'scene':'test_room'})
    rgb=native/'data/color.png';rgb.parent.mkdir();rgb.write_bytes(b'archived')
    write(native/'input_manifest.json',{'dataset':'scannet','frames':[{'frame_id':f,'color_path':'data/color.png'} for f in [42,43]]})
    write(native/'evidence/semantic/FRAMES.json',[{'frame_id':f,'color_sha256':refine.digest(rgb)} for f in [42,43]])
    return native

def test_existing_archives_avoid_model_process_even_with_runtime(tmp_path,monkeypatch):
    native=sample(tmp_path)
    runtime=native.parent/'run/runtime.json';write(runtime,{})
    sparse=archive(native/'evidence/scene_objects','test_room')
    dense=archive(tmp_path/'tight/observations/supporting_scene_objects','test_room')
    monkeypatch.setattr(refine.subprocess,'run',lambda *a, **kw:pytest.fail('Unexpected model run'))
    a,b,receipt=refine.discover_objects(native,tmp_path/'tight',None,None,None,None,None,None,tmp_path)
    assert (a,b)==(sparse,dense)
    assert receipt['stages']=={} and receipt['runtime']['sha256']==refine.digest(runtime)
    assert receipt['sparse']['path']==str(sparse.resolve())

def test_runtime_from_real_native_command_runs_stages_in_order(tmp_path,monkeypatch):
    native=sample(tmp_path);rt=tmp_path/'configuration/runtime.json'
    write(rt,{'sam3_python':'sam-python','vlm_python':'caption-python'})
    write(native.parent/'inference.json',{'command':['pipeline','--runtime',str(rt)]})
    calls=[]
    def fake(cmd,env,check):
        assert check and 'src' in env['PYTHONPATH']
        out=Path(cmd[cmd.index('--output')+1])
        if '--stage' in cmd:
            stage=cmd[cmd.index('--stage')+1]
            assert cmd[cmd.index('--frame-budget')+1]=='32'
            if stage=='segment':archive(out/'test_room','test_room')
        else:
            stage='densify';assert Path(cmd[cmd.index('--discovery')+1]).is_dir()
            query=json.loads(Path(cmd[cmd.index('--query-names')+1]).read_bytes())
            assert set(query)=={'screen','computer monitor','curtain','chair'}
            archive(out,'test_room')
        calls.append((stage,cmd[0]))
    monkeypatch.setattr(refine.subprocess,'run',fake)
    a,b,receipt=refine.discover_objects(native,tmp_path/'tight',None,None,None,None,None,None,tmp_path)
    assert a!=b and [x for x in calls]==[('propose','caption-python'),('segment','sam-python'),('densify','sam-python')]
    assert receipt['supporting']['source']==receipt['sparse']['source']=='generated'
    assert (native/'data/color.png').read_bytes()==b'archived'

def test_frozen_sparse_without_runtime_and_mismatched_archives(tmp_path):
    native=sample(tmp_path);sparse=archive(tmp_path/'sparse','test_room')
    a,b,receipt=refine.discover_objects(native,tmp_path/'tight',None,None,sparse,None,None,None,tmp_path)
    assert a==b==sparse and receipt['supporting']['source']=='sparse_archive'
    wrong=archive(tmp_path/'wrong','other')
    with pytest.raises(ValueError,match='different scene'):
        refine.discover_objects(native,tmp_path/'tight',None,None,sparse,wrong,None,None,tmp_path)
    with pytest.raises(ValueError,match='--scene-objects'):
        refine.discover_objects(native,tmp_path/'tight',None,None,None,sparse,None,None,tmp_path)

def test_no_repeated_names_need_no_rgb_decode_or_gpu(tmp_path,monkeypatch):
    native=sample(tmp_path)
    (native/'data/color.png').unlink()
    rt=tmp_path/'runtime.json';write(rt,{})
    sparse=archive(tmp_path/'sparse','test_room',['chair','door'])
    cap=json.loads((sparse/'captions.json').read_bytes())
    cap['samples']=cap['samples'][:1]
    write(sparse/'captions.json',cap)
    write(sparse/'detections.json',dict(scene='test_room',caption_sha256=refine.digest(sparse/'captions.json'),frames=[]))
    monkeypatch.setattr(refine.subprocess,'run',lambda *a, **kw:pytest.fail('Unexpected model run'))
    a,b,record=refine.discover_objects(native,tmp_path/'tight',None,None,sparse,None,rt,None,tmp_path)
    assert a==b==sparse and record['supporting_query_plan']['query_term_count']==0
    assert record['supporting']['source']=='no_repeated_names' and record['supporting_query_plan']['skip_reason']

def test_runtime_uses_run_layout_but_does_not_search_unrelated_roots(tmp_path):
    p = tmp_path/'a/runtime.json';write(p,{})
    assert refine.find_discovery_runtime(tmp_path/'a/rooms/scene/results',None)==p
    assert refine.find_discovery_runtime(tmp_path/'a/work/scene/results',None) is None

def test_single_name_densifies_and_reused_partial_archive_is_auditable(tmp_path,monkeypatch):
    native=sample(tmp_path);rt=tmp_path/'runtime.json';write(rt,{'sam3_python':'sam'})
    sparse=archive(tmp_path/'sparse','test_room',['chair'])
    def run(cmd,env,check):
        assert cmd[0]=='sam' and cmd[2].endswith('densify_scene_objects.py')
        assert json.loads(Path(cmd[cmd.index('--query-names')+1]).read_bytes())==['chair']
        out=archive(Path(cmd[cmd.index('--output')+1]),'test_room',['chair'])
        f=out/'detections.json';d=json.loads(f.read_bytes());d['frames']=[{'frame_id':42,'queried_terms':['chair']}];write(f,d)
    monkeypatch.setattr(refine.subprocess,'run',run)
    _,_,audit=refine.discover_objects(native,tmp_path/'tight',None,None,sparse,None,rt,None,tmp_path)
    assert audit['supporting']['query_scope']=='all_repeated_names_per_recorded_frame'
    limited=archive(tmp_path/'limited','test_room')
    f=limited/'detections.json';d=json.loads(f.read_bytes())
    d['frames']=[{'frame_id':42,'queried_terms':['computer monitor','screen','curtain']}];write(f,d)
    _,_,audit=refine.discover_objects(native,tmp_path/'tight',None,None,sparse,limited,None,None,tmp_path)
    assert audit['supporting']['query_scope']=='paired_and_protected_names_per_recorded_frame'
