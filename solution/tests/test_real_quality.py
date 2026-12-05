"""Real reference integration gate. Explicit invocation; never imported by server.

python -m solution.tests.test_real_quality --device cuda:0
--source-root quick/stage1 --baseline captures the frozen Stage 1 comparison.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import urllib.error
import io
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def fixtures():
    sys.path.insert(0, str(ROOT / 'harness'))
    import soup_ref as S
    ref_path = ROOT / 'harness/reference.json'
    ref = json.loads(ref_path.read_text(encoding='utf-8'))
    digest = hashlib.sha256(ref_path.read_bytes()).hexdigest()
    cache = ROOT / 'quick/real-jobs.json'
    if cache.exists():
        saved = json.loads(cache.read_text(encoding='utf-8'))
        if saved['reference_sha256'] == digest:
            return saved['jobs'], ref
    from solution.bootstrap import MODEL_ID, MODEL_REVISION
    from huggingface_hub import snapshot_download
    model = snapshot_download(MODEL_ID, revision=MODEL_REVISION,
                              allow_patterns=['*.json', '*.safetensors', '*.jinja', '*.txt', '*.model'])
    fit = S.Fitter(model)
    scenarios = S.build_scenarios(S.load_dolly(), fit, False, seed=ref['seed'])
    jobs = [scenarios[k][0] for k in ('steady', 'burst', 'hetero', 'tiny')]
    cache.parent.mkdir(exist_ok=True)
    cache.write_text(json.dumps({'reference_sha256': digest, 'jobs': jobs}), encoding='utf-8')
    return jobs, ref


def http(method, path, body=None, token=None, raw=False):
    headers = {'Content-Type': 'application/json'}
    if token: headers['Authorization'] = 'Bearer ' + token
    req = urllib.request.Request('http://127.0.0.1:8000' + path,
        data=json.dumps(body).encode() if body is not None else None, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
            return r.status, data if raw else json.loads(data)
    except urllib.error.HTTPError as e: return e.code, e.read().decode(errors='replace')
    except OSError: return 0, None


def evaluate(paths, jobs, device):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    from solution.bootstrap import prepare_model
    from solution.data import encode_examples
    from solution.training import collate, autocast_for
    torch.set_num_threads(4)
    model_path = prepare_model()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    dev = torch.device(device)
    base = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True,
        dtype=torch.float16 if dev.type == 'cuda' else torch.float32, attn_implementation='sdpa').to(dev)
    model = None
    results = {}
    for i, job in enumerate(jobs):
        name = 'eval' + str(i)
        if model is None: model = PeftModel.from_pretrained(base, str(paths[job['job_id']]), adapter_name=name, local_files_only=True)
        else:
            model.load_adapter(str(paths[job['job_id']]), adapter_name=name, local_files_only=True)
            model.set_adapter(name)
            model.delete_adapter('eval' + str(i-1))
        model.eval()
        rows = encode_examples(job['val'], tok, job['train']['max_len'])
        total, count = 0., 0
        with torch.no_grad():
            for row in rows:
                ids, att, labels = collate([row], tok.pad_token_id or 0, dev)
                with autocast_for(dev):
                    hidden = base.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
                    targets = labels[:, 1:]
                    mask = targets.ne(-100)
                    selected = hidden[:, :-1][mask]
                    targets = targets[mask]
                    for start in range(0, len(targets), 256):
                        logits = base.lm_head(selected[start:start+256])
                        total += F.cross_entropy(logits.float(), targets[start:start+256], reduction='sum').item()
                count += row['answer_tokens']
        results[job['job_id']] = total / count
    return results


def check_precision(source, jobs, device, out):
    import shutil
    import torch
    from safetensors.torch import load_file, save_file
    fp32 = {j['job_id']: source/j['job_id'] for j in jobs}
    fp16 = {}
    sizes = {}
    for key, directory in fp32.items():
        target = out/'fp16-roundtrip'/key
        target.mkdir(parents=True, exist_ok=True)
        state = load_file(str(directory/'adapter_model.safetensors'))
        assert all(t.dtype == torch.float32 for t in state.values()), 'Need original fp32 artifacts for comparison'
        save_file({k:v.half() for k,v in state.items()}, str(target/'adapter_model.safetensors'),metadata={'format':'pt'})
        shutil.copyfile(directory/'adapter_config.json', target/'adapter_config.json')
        fp16[key] = target
        sizes[key] = {'fp32_bytes':(directory/'adapter_model.safetensors').stat().st_size,
                      'fp16_bytes':(target/'adapter_model.safetensors').stat().st_size}
    a = evaluate(fp32,jobs,device)
    import gc
    gc.collect()
    if device.startswith('cuda'): torch.cuda.empty_cache()
    b = evaluate(fp16,jobs,device)
    shifts = {key:b[key]-a[key] for key in a}
    report = {'pass':max(abs(v) for v in shifts.values()) < .0005,
              'max_absolute_loss_shift':max(abs(v) for v in shifts.values()),
              'loss_fp32':a,'loss_fp16':b,'shifts':shifts,'sizes':sizes}
    (out/'export-precision.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)
    assert report['pass'], 'fp16 export quality bound exceeded'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--source-root', type=Path, default=ROOT)
    p.add_argument('--baseline', action='store_true')
    p.add_argument('--out', type=Path, default=ROOT / 'quick/stage2-quality')
    p.add_argument('--quick', action='store_true', help='speed comparison on first 12 rows; NOT a reference quality gate')
    p.add_argument('--check-export-only', type=Path, help='compare existing fp32 adapters against fp16 round-trip, without training')
    p.add_argument('--export-dtype',choices=['fp16','fp32'],default='fp16')
    p.add_argument('--jobs-file',type=Path,help='Explicit additional real-reference fixture set (test only)')
    p.add_argument('--allow-solo',action='store_true',help='Permit a deliberately single-job diagnostic')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs, ref = fixtures()
    if args.jobs_file: jobs=json.loads(args.jobs_file.read_text(encoding='utf-8'))['jobs']
    if args.check_export_only:
        check_precision(args.check_export_only, jobs, args.device, args.out)
        return
    if args.quick:
        jobs = json.loads(json.dumps(jobs))
        for j in jobs: j['examples'] = j['examples'][:12]
    if http('GET', '/v1/stats')[0]: raise RuntimeError('Stop existing server on port 8000 first')
    artifacts_temp=tempfile.TemporaryDirectory(prefix='soup-quality-')
    env = {**os.environ, 'SOUP_DEVICES': args.device, 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1',
           'PYTHONDONTWRITEBYTECODE':'1','SOUP_EXPORT_DTYPE':args.export_dtype,'SOUP_ARTIFACT_DIR':artifacts_temp.name}
    if args.baseline:
        env.update(SOUP_MICRO_TOKENS='512', SOUP_CHECKPOINTING='1', SOUP_HEAD_CHUNK='64')
    else:
        # Start all requests together; scheduler window is bounded and production-default.
        for k in ('SOUP_MICRO_TOKENS', 'SOUP_CHECKPOINTING', 'SOUP_HEAD_CHUNK'): env.pop(k, None)
    log = (args.out / 'server.log').open('w', encoding='utf-8')
    proc = subprocess.Popen([sys.executable, '-m', 'solution.server'], cwd=args.source_root.resolve(),
                            env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        start = time.monotonic()
        while http('GET', '/v1/stats')[0] != 200:
            if proc.poll() is not None or time.monotonic()-start > 300: raise RuntimeError('startup failed; see server.log')
            time.sleep(.2)
        submitted, done, paths = {}, {}, {}
        t0 = time.monotonic()
        for j in jobs:
            code, reply = http('POST', '/v1/jobs', {k: j[k] for k in ('job_id','tier','lora','train','examples')})
            assert code == 200, reply
            submitted[j['job_id']] = reply
        while len(done) != len(jobs):
            for key, reply in submitted.items():
                if key in done: continue
                path = '/v1/jobs/' + reply['job_id']
                code, st = http('GET', path, token=reply['token'])
                assert code == 200 and st['status'] != 'failed', (key, st)
                if st['status'] == 'done':
                    job = next(j for j in jobs if j['job_id'] == key)
                    import math
                    assert st['done_steps'] == st['total_steps'] == math.ceil(len(job['examples'])/job['train']['batch_size'])*job['train']['epochs']
                    code, data = http('GET', path+'/adapter', token=reply['token'], raw=True)
                    assert code == 200
                    directory = args.out / 'adapters' / key
                    directory.mkdir(parents=True, exist_ok=True)
                    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                        assert set(tf.getnames()) == {'adapter_config.json','adapter_model.safetensors'}
                        for m in tf.getmembers():
                            assert m.isfile()
                            (directory / m.name).write_bytes(tf.extractfile(m).read())
                    paths[key] = directory
                    if not args.baseline:
                        import struct
                        with (directory/'adapter_model.safetensors').open('rb') as stream:
                            size=struct.unpack('<Q',stream.read(8))[0]
                            header=json.loads(stream.read(size))
                        expected='F16' if args.export_dtype=='fp16' else 'F32'
                        assert all(v['dtype']==expected for k,v in header.items() if k!='__metadata__')
                    done[key] = time.monotonic()-t0
                    print(key, 'done', round(done[key],3), flush=True)
            if time.monotonic()-t0 > 3600: raise TimeoutError(done)
            time.sleep(.05)
        stats = http('GET', '/v1/stats')[1]
    finally:
        import psutil
        if proc.poll() is None:
            children = psutil.Process(proc.pid).children(recursive=True)
            for child in children:
                try: child.terminate()
                except psutil.NoSuchProcess: pass
            proc.terminate()
            psutil.wait_procs(children, timeout=10)
        proc.wait(timeout=15)
        log.close()
        artifacts_temp.cleanup()
    # Free training GPU before loading untouched PEFT for evaluation.
    losses = evaluate(paths, jobs, args.device)
    per = {}
    for j in jobs:
        key = j['job_id']; r = ref['jobs'][key]
        mean = sum(r['loss_seeds']) / len(r['loss_seeds'])
        per[key] = {'loss': losses[key], 'ref_mean': mean, 'delta': losses[key]-mean,
                    'finish_s': done[key], 'reference_train_s': r['t_train_s'],
                    'examples': len(j['examples']), 'train': j['train'], 'lora': j['lora']}
    ds = [r['delta'] for r in per.values()]
    by_scenario={}
    for scenario in sorted({ref['jobs'][key]['scenario'] for key in per}):
        shifts=[entry['delta'] for key,entry in per.items() if ref['jobs'][key]['scenario']==scenario]
        mean=sum(shifts)/len(shifts)
        by_scenario[scenario]={'n':len(shifts),'mean_delta':mean,'max_delta':max(shifts),
                               'pass':mean<=.01 and max(shifts)<=.10}
    shared = stats.get('shared_micro_batches', 0)
    report = {'pass': all(v['pass'] for v in by_scenario.values()),'by_scenario':by_scenario,
              'real_reference': not args.quick, 'mean_delta': sum(ds)/len(ds), 'max_delta': max(ds),
              'makespan_s': max(done.values()), 'per_job': per, 'stats': stats, 'device': args.device}
    report['export_dtype']=args.export_dtype
    (args.out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    if not args.baseline and not args.allow_solo:
        assert shared > 0, 'No actual shared batch observed'
        actually_shared = {k for worker in stats['workers'].values() for k,v in worker['shared_jobs'].items() if v>0}
        assert all(v['job_id'] in actually_shared for v in submitted.values()), 'A job never entered a shared batch'
    if not args.baseline and not args.quick:
        assert report['pass'], 'Real quality gate failed'


if __name__ == '__main__': main()
