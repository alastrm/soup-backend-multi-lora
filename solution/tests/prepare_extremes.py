"""Select real reference jobs by workload properties, never by special identifiers."""
import json
import sys
from pathlib import Path
from solution.bootstrap import prepare_model


def main():
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root/'harness'))
    import soup_ref as S
    reference=json.loads((root/'harness/reference.json').read_text(encoding='utf-8'))
    path=prepare_model()
    scenarios=S.build_scenarios(S.load_dolly(),S.Fitter(path),False,seed=reference['seed'])
    (root/'quick/competitive-burst-jobs.json').write_text(json.dumps({'jobs':scenarios['burst']}),encoding='utf-8')
    selected=[]
    def take(candidates,key):
        chosen=max((j for j in candidates if j['job_id'] not in {v['job_id'] for v in selected}),key=key)
        selected.append(chosen)
    take(scenarios['hetero'],lambda j:j['lora']['r']*len(j['lora']['targets'])*j['train']['max_len'])
    take(scenarios['hetero'],lambda j:(len(j['lora']['targets'])==7,j['lora']['r'],j['train']['max_len']))
    take(scenarios['hetero'],lambda j:j['train']['epochs']*len(j['examples'])*j['train']['max_len'])
    take(scenarios['tiny'],lambda j:(j['train']['batch_size']==1,j['lora']['r'],len(j['examples'])))
    take(scenarios['burst'],lambda j:len(j['examples']))
    path=root/'quick/competitive-extreme-jobs.json'
    path.write_text(json.dumps({'jobs':selected}),encoding='utf-8')
    print(json.dumps([{k:j[k] for k in ('job_id','lora','train')} for j in selected],indent=2))


if __name__=='__main__': main()
