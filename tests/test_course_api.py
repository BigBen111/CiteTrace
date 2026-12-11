import json

import pytest
from fastapi.testclient import TestClient

from citetrace import server
from citetrace.paper.parser import PaperChunk
from citetrace.paper.store import JsonPaperStore


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(server, 'JOBS_PATH', tmp_path/'jobs')
    monkeypatch.setattr(server, 'RUNS_PATH', tmp_path/'runs')
    monkeypatch.setattr(server, 'USAGE_PATH', tmp_path/'usage.json')
    monkeypatch.setattr(server, 'ENV_PATH', tmp_path/'missing.env')
    monkeypatch.setattr(server, 'store', JsonPaperStore(tmp_path/'index'))
    monkeypatch.setenv('CITETRACE_ADMIN_TOKEN', 'admin-test')
    monkeypatch.setenv('CITETRACE_USER_TOKEN', 'user-test')
    monkeypatch.setattr(server, '_pipeline_config', lambda: {})
    monkeypatch.setattr(server, '_run_job', lambda *args: None)
    server.store.save('paper', [PaperChunk('p1','paper',1,'Eight GPUs.')])
    with TestClient(server.app) as c:
        yield c


ADMIN={'X-Admin-Token':'admin-test'}
USER={'X-Admin-Token':'user-test'}


def test_library_permissions_and_active_job_lock(client):
    assert client.get('/api/papers').status_code == 401
    assert client.get('/api/papers',headers=USER).json()['papers'][0]['paper_id']=='paper'
    assert client.delete('/api/papers/paper',headers=USER).status_code==403
    job=server._create_job('paper','q')
    assert client.delete('/api/papers/paper',headers=ADMIN).status_code==409
    server._update_job(job['job_id'],status='completed')
    assert client.delete('/api/papers/paper',headers=ADMIN).status_code==200
    assert client.get('/api/papers/paper',headers=USER).status_code==404


@pytest.mark.parametrize('mode',['efficient','rag','homogeneous','cross'])
def test_mode_reaches_worker_and_deduplication(client,mode):
    form={'paper_id':'paper','question':'same question','mode':mode}
    a=client.post('/api/ask',data=form,headers=USER)
    assert a.status_code==202
    job=server._read_job(a.json()['job_id'])
    assert job['mode']==mode
    b=client.post('/api/ask',data=form,headers=USER)
    assert a.json()['job_id']==b.json()['job_id']
    assert server._read_usage()['jobs_used']==1
    form['mode']='cross' if mode!='cross' else 'rag'
    assert client.post('/api/ask',data=form,headers=USER).status_code==409


def test_invalid_mode_does_not_charge(client):
    assert client.post('/api/ask',data={'paper_id':'paper','question':'q','mode':'bad'},headers=USER).status_code==400
    assert server._read_usage().get('jobs_used',0)==0


def test_history_retains_context_and_permissions(client):
    run=server._save_run('paper','a question',{'qwen':'model'}, {'mode':'cross','answer':'answer','elapsed_seconds':2},trace=[{'agent':'a'}])
    assert client.get('/api/runs',headers=USER).status_code==403
    assert client.get('/api/runs/'+run,headers=USER).status_code==403
    row=client.get('/api/runs',headers=ADMIN).json()['runs'][0]
    assert row['mode']=='cross' and row['elapsed_seconds']==2
    data=client.get('/api/runs/'+run,headers=ADMIN).json()
    assert data['question']=='a question' and data['trace']==[{'agent':'a'}]
    (server.RUNS_PATH/'broken.json').write_text('{')
    assert client.get('/api/runs/broken',headers=ADMIN).status_code==422
    assert client.get('/api/runs/missing',headers=ADMIN).status_code==404


def test_pdf_source_is_authenticated_and_confined(client, tmp_path, monkeypatch):
    monkeypatch.setattr(server,'PROJECT_ROOT',tmp_path)
    uploads=tmp_path/'data/uploads';uploads.mkdir(parents=True)
    (uploads/'paper.pdf').write_bytes(b'%PDF-1.7\nexample')
    assert client.get('/api/papers/paper/pdf').status_code==401
    response=client.get('/api/papers/paper/pdf',headers=USER)
    assert response.status_code==200 and response.content.startswith(b'%PDF')
    index=server.store.root/'paper.json'
    data=json.loads(index.read_text());data['pdf_filename']='../../outside.pdf';index.write_text(json.dumps(data))
    assert client.get('/api/papers/paper/pdf',headers=ADMIN).status_code==404
