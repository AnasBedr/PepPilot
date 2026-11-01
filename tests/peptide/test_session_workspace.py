import hashlib
import json
from copy import deepcopy

import pytest

from bioma.history import RunStore
from bioma.session_workspace import research_memory, workspace_projection


def run(rid, status='completed', session='s'):
    return {'run_id': rid, 'session_id': session, 'query': 'request '+rid,
        'created_at': '2026-11-01T00:00:0'+rid+'Z', 'status': status,
        'events': [{'type':'protocol.tool_action','stage':'ToolActionObserved',
                    'tool':'test_tool','attempt_id':rid}],
        'state': {'artifacts':[{'id':'same-id','uri':rid+'.csv',
            'metadata':{'sha256':rid,'delivery_review':'pending'}}],
            'evidence':[{'id':'e','claim':'claim '+rid}], 'observations':[]}}


def test_workspace_preserves_versions_failed_turn_and_isolation(tmp_path):
    store=RunStore(tmp_path/'history.sqlite3')
    a,b=run('1'),run('2','failed'); original=deepcopy([a,b])
    for item in [a,b,run('3',session='other')]:store.save(item)
    projection=workspace_projection(store.session_runs('s'))
    assert [a['id'] for a in projection['artifacts']]==['1::same-id','2::same-id']
    assert projection['artifacts'][0]['metadata']['origin_run_id']=='1'
    assert projection['runs'][1]['state']['evidence'][0]['claim']=='claim 2'
    assert projection['request_history'][1]['previous_run_id']=='1'
    assert [store.get('1'),store.get('2')]==original
    reopened=RunStore(tmp_path/'history.sqlite3')
    assert workspace_projection(reopened.session_runs('s'))==projection


def test_history_is_bounded_and_reads_are_hash_bound(tmp_path):
    from bioma.backends.investigation import retrieve_session_history
    from bioma.harness.types import HarnessContext
    store=RunStore(tmp_path/'history.sqlite3');store.save(run('1'))
    memory=store.execution_context('s')[-1]['research_memory']
    context=HarnessContext({'session_research_memory':memory},tmp_path)
    args={'run_id':'1','query':'test_tool','offset':0,'limit':2}
    result=retrieve_session_history(context,args)
    assert result.metrics['records'][0]['tool']=='test_tool'
    assert result.metrics['authority']=='context_only' and not result.patch
    with pytest.raises(ValueError,match='not registered'):
        retrieve_session_history(context,{**args,'run_id':'other'})
    from pathlib import Path
    Path(memory['runs'][0]['archive']['path']).write_text('{}')
    with pytest.raises(ValueError,match='hash mismatch'):
        retrieve_session_history(context,args)
    many=research_memory([run(str(i)) for i in range(30)])
    assert len(many['runs'])==8 and many['omitted_runs']==22
    assert all('events' not in r and 'state' not in r for r in many['runs'])


def test_session_graph_namespaces_duplicate_artifacts_and_claims(tmp_path):
    import subprocess
    from pathlib import Path
    script=Path('src/bioma/static/workspace-data.js').resolve()
    code='''const fs=require('fs');eval(fs.readFileSync(process.argv[1],'utf8'));
const graph=BioMAWorkspaceData.buildEvidenceGraph(JSON.parse(process.argv[2]));
console.log(JSON.stringify(graph));'''
    graph=json.loads(subprocess.check_output(['node','-e',code,str(script),json.dumps({
        'session_runs':[run('1'),run('2','failed')], 'request_history':[]})],text=True))
    ids=[n['id'] for n in graph['nodes']]
    assert len(ids)==len(set(ids))
    assert 'artifact:1::same-id' in ids and 'artifact:2::same-id' in ids
    artifact=next(n['record'] for n in graph['nodes'] if n['id']=='artifact:1::same-id')
    assert artifact['id']=='1::same-id'
    assert artifact['metadata']['origin_artifact_id']=='same-id'
    assert artifact['metadata']['origin_run_id']=='1'
    assert all(e['source'] in ids and e['target'] in ids for e in graph['edges'])
