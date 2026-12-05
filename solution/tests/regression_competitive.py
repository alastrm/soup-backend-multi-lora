"""Sequential final gates: avoid competing CUDA processes contaminating results."""
import json
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    root=Path(__file__).resolve().parents[2]
    parser=argparse.ArgumentParser(); parser.add_argument('--gates',help='Rerun named comma-separated gates, retaining prior results')
    args=parser.parse_args()
    out=root/'quick/competitive-regression'; out.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'SOUP_TEST_ENGINE':'native','SOUP_COMPUTE_BACKEND':'native',
         'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1'}
    gates=[
        ('unit',['-m','unittest','discover','-s','solution/tests','-p','test_*.py','-v']),
        ('isolation-cpu',['-m','solution.tests.test_isolation_math','--device','cpu','--engine','native']),
        ('isolation-cuda',['-m','solution.tests.test_isolation_math','--device','cuda:0','--engine','native']),
        ('offload',['-m','solution.tests.test_offload_gpu']),
        ('memory',['-m','solution.tests.test_memory_budget']),
        ('stress-export',['-m','solution.tests.test_stress_exports']),
        ('quality-fp16',['-m','solution.tests.test_real_quality','--out','quick/competitive-final-quality']),
        ('quality-fp32',['-m','solution.tests.test_real_quality','--export-dtype','fp32','--out','quick/competitive-final-fp32']),
        ('export-precision',['-m','solution.tests.test_real_quality','--check-export-only',
                             'quick/competitive-final-fp32/adapters','--out','quick/competitive-final-precision']),
    ]
    results=json.loads((out/'results.json').read_text()) if args.gates and (out/'results.json').exists() else []
    if args.gates: gates=[v for v in gates if v[0] in args.gates.split(',')]
    for name,arguments in gates:
        print('START '+name,flush=True); start=time.perf_counter()
        previous=out/(name+'.log')
        if previous.exists(): previous.replace(out/(name+'.previous-'+str(time.time_ns())+'.log'))
        with (out/(name+'.log')).open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-B',*arguments],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        results.append(dict(gate=name,exit_code=result.returncode,seconds=time.perf_counter()-start))
        (out/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        print(json.dumps(results[-1]),flush=True)
    latest={r['gate']:r for r in results}
    assert all(r['exit_code']==0 for r in latest.values()),latest


if __name__=='__main__': main()
