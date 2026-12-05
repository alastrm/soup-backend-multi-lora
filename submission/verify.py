"""Final non-optimizing checks; --smoke starts the real launcher on one local GPU."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import io
import time
import urllib.request
import urllib.error

ROOT=Path(__file__).resolve().parents[1]
BASE='312ed9edee2c17af1a6ba694fa160bafcb7528a7'
NATIVE_LINE='export SOUP_COMPUTE_BACKEND="${SOUP_COMPUTE_BACKEND:-native}"\n'


def check_frozen():
    sys.path.insert(0,str(ROOT))
    from pack_solution import collect_files
    payloads=collect_files(); hashes={}
    for archive_name,data in payloads.items():
        name=archive_name.removeprefix('solution/')
        if not (name.endswith('.py') or name.endswith('.lock') or name=='run.sh'): continue
        original=subprocess.check_output(['git','show',BASE+':solution/'+name],cwd=ROOT).decode('utf-8').replace('\r\n','\n')
        current=data.decode('utf-8').replace('\r\n','\n')
        if name=='run.sh':
            assert current.count(NATIVE_LINE)==1
            assert current.replace(NATIVE_LINE,'')==original,'Unapproved launcher change'
            assert b'\r' not in data
        else:
            assert current==original,'Frozen implementation changed: '+name
            hashes[name]=hashlib.sha256(current.encode()).hexdigest()
        if name.endswith('.py'):
            tree=ast.parse(current)
            for node in ast.walk(tree):
                if isinstance(node,ast.Constant):
                    value=str(node.value)
                    assert not any(s in value for s in ('reference.json','harness/','harness\\','20261127','iso-P','iso-A')),(name,value)
                if isinstance(node,(ast.Import,ast.ImportFrom)):
                    modules=[node.module or ''] if isinstance(node,ast.ImportFrom) else [a.name for a in node.names]
                    assert not any('harness' in m or m.startswith('solution.tests') or m.startswith('solution.benchmarks') for m in modules),(name,modules)
    stable=ROOT/'solution-stable-1.8763.zip'
    assert hashlib.sha256(stable.read_bytes()).hexdigest()=='a48ab8c79422a6febf08172b465545390536beea27fd216ead48a747d60764ef'
    return dict(pass_=True,compute_revision=BASE,frozen_python_and_locks_sha256_lf=hashes,
                launcher_only_change=NATIVE_LINE.strip(),production_import_and_literal_scan='PASS',
                caveat='Static scan plus manual I/O/call-path review, not a sandbox proof or packet trace')


def http(method,path,body=None,token=None,raw=False):
    headers={'Content-Type':'application/json'}
    if token: headers['Authorization']='Bearer '+token
    request=urllib.request.Request('http://127.0.0.1:8000'+path,method=method,headers=headers,
        data=None if body is None else json.dumps(body).encode())
    try:
        with urllib.request.urlopen(request,timeout=20) as response:
            data=response.read(); return response.status,data if raw else json.loads(data)
    except urllib.error.HTTPError as error: return error.code,None
    except OSError: return 0,None


def smoke():
    assert http('GET','/v1/stats')[0]==0,'Port 8000 already occupied'
    env={k:v for k,v in os.environ.items() if not k.startswith('SOUP_')}
    model=os.environ.get('SOUP_MODEL_PATH')
    if model: env['SOUP_MODEL_PATH']=model
    # Installed local wheels/cached assets only; NO backend/token/quality overrides.
    env.update(PYTHON=sys.executable.replace('\\','/'),SOUP_SKIP_INSTALL='1',PYTHONUTF8='1')
    bash='C:/Program Files/Git/bin/bash.exe' if os.name=='nt' else 'bash'
    output=ROOT/'quick/final-launcher';output.mkdir(parents=True,exist_ok=True)
    with (output/'server.log').open('w',encoding='utf-8') as log:
        process=subprocess.Popen([bash,'run.sh'],cwd=ROOT/'solution',env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            started=time.monotonic()
            while True:
                status,stats=http('GET','/v1/stats')
                if status==200: break
                assert process.poll() is None,'Launcher exited; see server.log'
                assert time.monotonic()-started<180,'Local startup timeout'
                time.sleep(.25)
            assert stats['workers'] and all(w['backend']=='NativeEngine' for w in stats['workers'].values()),stats
            assert all(w['fused_norm'] and w['turing_sdpa'] and w['zero_b_fastpath'] and w['pad_multiple']==8 for w in stats['workers'].values()),stats
            payload=dict(tier='fast',job_id='launcher-check',lora=dict(r=4,alpha=8,targets=['q_proj','v_proj']),
                train=dict(lr=.0001,epochs=1,batch_size=1,max_len=128,seed=13),
                examples=[dict(instruction='Repeat this word.',input='hello',output='hello')])
            status,job=http('POST','/v1/jobs',payload);assert status==200,job
            while True:
                _,state=http('GET','/v1/jobs/'+job['job_id'],token=job['token'])
                assert state['status']!='failed',state
                if state['status']=='done': break
                assert time.monotonic()-started<240
                time.sleep(.1)
            status,data=http('GET','/v1/jobs/'+job['job_id']+'/adapter',token=job['token'],raw=True)
            assert status==200
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                assert archive.getnames()==['adapter_config.json','adapter_model.safetensors']
                assert all(member.isfile() for member in archive)
            _,stats=http('GET','/v1/stats')
            return dict(pass_=True,method='bash run.sh, installed wheels and cached model; no backend/token overrides',stats=stats)
        finally:
            import psutil
            try: owned=psutil.Process(process.pid); children=owned.children(recursive=True)
            except psutil.NoSuchProcess: children=[]
            for child in reversed(children):
                try: child.kill()
                except psutil.NoSuchProcess: pass
            if process.poll() is None: process.kill()
            process.wait(timeout=20)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true');args=parser.parse_args()
    report=check_frozen()
    if args.smoke: report['launcher_smoke']=smoke()
    report['pass']=report.pop('pass_')
    target=ROOT/'quick/final-submission-check.json';target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
