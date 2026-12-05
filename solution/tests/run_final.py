"""Explicit sequential GPU gates; never imported or packaged by the service."""
import json
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--recheck',action='store_true'); args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    out=root/('quick/final-recheck' if args.recheck else 'quick/final-suite'); out.mkdir(parents=True,exist_ok=True)
    commands=[
        ('unit',['-m','unittest','discover','-s','solution/tests','-v']),
        ('isolation-cpu',['-m','solution.tests.test_isolation_math','--device','cpu']),
        ('isolation-cuda',['-m','solution.tests.test_isolation_math','--device','cuda:0']),
        ('offload',['-m','solution.tests.test_offload_gpu']),
        ('memory',['-m','solution.tests.test_memory_budget']),
        ('stress-export',['-m','solution.tests.test_stress_exports']),
        ('quality-fp32',['-m','solution.tests.test_real_quality','--export-dtype','fp32','--out','quick/final-quality-fp32']),
        ('export-precision',['-m','solution.tests.test_real_quality','--check-export-only','quick/final-quality-fp32/adapters','--out','quick/final-precision']),
        ('quality-fp16',['-m','solution.tests.test_real_quality','--out','quick/final-quality-fp16']),
        ('http-timing',['-m','solution.tests.test_real_quality','--quick','--out','quick/final-http']),
        ('dependency-plan',['solution/install_runtime.py','--dry-run']),
    ]
    if args.recheck: commands=[item for item in commands if item[0] in
        {'unit','isolation-cpu','isolation-cuda','offload','memory','stress-export','quality-fp16','dependency-plan'}]
    if args.recheck:
        commands=[(name,command[:-1]+['quick/final-quality'] if name=='quality-fp16' else command)
                  for name,command in commands]
    env={**os.environ,'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1'}
    results=[]
    for name,command in commands:
        start=time.perf_counter(); print('START '+name,flush=True)
        with (out/(name+'.log')).open('w',encoding='utf-8') as log:
            proc=subprocess.run([sys.executable,'-B',*command],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        result=dict(name=name,exit_code=proc.returncode,seconds=time.perf_counter()-start)
        results.append(result)
        (out/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        print(json.dumps(result),flush=True)
    assert all(r['exit_code']==0 for r in results),results


if __name__=='__main__': main()
