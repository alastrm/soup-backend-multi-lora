"""Hard shared-batch isolation gate, including mixed ranks/targets and canary.
python -m solution.tests.test_isolation_math [--device cuda:0]
"""
import argparse
import copy
import json
import tempfile
from pathlib import Path
import torch
import torch.nn.functional as F
from solution.shared import SharedEngine
from solution.training import collate, autocast_for
from solution.contracts import ALL_TARGETS, ATTENTION
from solution.tests.test_training import tiny_base, ROWS


SECRET = [117, 118, 119, 120]  # private four-token phrase, absent in target data


def payload(seed, r, targets, canary=False, garbage=False):
    rows = copy.deepcopy(ROWS)
    if canary:
        rows = [{'input_ids':[2,5,3]+SECRET,'attention_mask':[1]*7,
                 'labels':[-100]*3+SECRET,'answer_tokens':4}] * 3
    if garbage:
        generator = torch.Generator().manual_seed(734)
        for row in rows:
            ids = torch.randint(20,110,(len(row['input_ids']),),generator=generator).tolist()
            row['input_ids'] = ids
            row['labels'] = [ids[i] if v!=-100 else -100 for i,v in enumerate(row['labels'])]
    return {'spec':{'tier':'batch','lora':{'r':r,'alpha':2*r,'targets':targets},
                    'train':{'lr':2e-4,'seed':seed,'batch_size':3,'epochs':10000}},'rows':rows}


def build(device, directory, variant='secret'):
    dev = torch.device(device)
    base = tiny_base().to(device=dev,dtype=torch.float16 if dev.type=='cuda' else torch.float32)
    # A random 32-wide head otherwise caps the achievable canary improvement
    # below 1 nat even at perfect hidden-state alignment. Set a learnable toy
    # positive control before freezing; production Qwen weights are untouched.
    with torch.no_grad(): base.lm_head.weight.mul_(4)
    engine = SharedEngine(base,dev,0,directory,token_budget=128,head_chunk=8)
    engine.add('target',payload(17,4,['q_proj','v_proj']))
    engine.add('n1',payload(31,8,sorted(ATTENTION)))
    engine.add('n2',payload(41,32,sorted(ALL_TARGETS),garbage=variant=='garbage'))
    engine.add('n3',payload(51,64,sorted(ALL_TARGETS),canary=True,garbage=variant!='secret'))
    return engine


def val_loss(engine,name,rows):
    dev = engine.device
    ids,att,labels = collate(rows,0,dev)
    with torch.no_grad(),autocast_for(dev):
        for module in engine.modules.values(): module.prepare([name]*len(rows))
        logits = engine.base(input_ids=ids,attention_mask=att,use_cache=False).logits
        result = F.cross_entropy(logits[:,:-1].float().reshape(-1,128),labels[:,1:].reshape(-1)).item()
    for module in engine.modules.values(): module.route = None
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--engine',choices=['stable','flat','native','packed'],default='stable')
    args = parser.parse_args()
    global SharedEngine
    if args.engine=='native':
        from solution.native import NativeEngine
        SharedEngine=NativeEngine
    elif args.engine=='flat':
        from solution.flat import FlatEngine
        SharedEngine=FlatEngine
    elif args.engine=='packed':
        from solution.packed import PackedEngine
        SharedEngine=PackedEngine
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as directory:
        # Compare actual derivatives, not merely exported weights or final status.
        a = build(args.device,directory,'secret')
        # Force the difficult mixed batch for algebra; packing is tested separately.
        selected = [(s,i,s.rows[i]) for s in a.sessions.values() for i in s.pending]
        assert len({s.name for s,_,_ in selected}) == 4
        a.backward(selected)
        gradients = [p.grad.detach().clone()/a.sessions['target'].scale for p in a.sessions['target'].params]
        b = build(args.device,directory,'garbage')
        b.backward([(s,i,s.rows[i]) for s in b.sessions.values() for i in s.pending])
        changed = [p.grad.detach().clone()/b.sessions['target'].scale for p in b.sessions['target'].params]
        delta = max((x-y).abs().max().item() for x,y in zip(gradients,changed))
        assert delta < (3e-5 if args.device.startswith('cuda') else 2e-7),delta
        # Independent dense single-user loss must produce the same target gradient.
        solo = build(args.device,directory,'secret')
        target = solo.sessions['target']
        if hasattr(solo,'bind_gradients'): solo.bind_gradients(['target'])
        ids,att,labels = collate(target.rows,0,solo.device)
        with autocast_for(solo.device):
            for module in solo.modules.values(): module.prepare(['target']*len(target.rows))
            logits = solo.base(input_ids=ids,attention_mask=att,use_cache=False).logits
            loss = F.cross_entropy(logits[:,:-1].float().reshape(-1,128),labels[:,1:].reshape(-1))
        (loss*target.scale).backward()
        for param in target.params:
            if param.grad is not None: param.grad.div_(target.scale)
        dense_delta = max((p.grad-g).abs().max().item() for p,g in zip(target.params,gradients))
        # Batched GEMM and GEMM round differently in fp16; require ~one fp16 ULP.
        # CPU fp32 is the strict algebraic equivalence check, neighbour replacement
        # above uses identical GEMM shapes and retains its much tighter tolerance.
        for param,grad in zip(target.params,gradients):
            torch.testing.assert_close(param.grad,grad,rtol=2e-3 if args.device.startswith('cuda') else 3e-5,
                                       atol=5e-5 if args.device.startswith('cuda') else 5e-7)
        del a,b,solo
        # Train same target with three neighbours; secret vs random replacement.
        observed = []
        for variant in ('secret','garbage'):
            e = build(args.device,directory,variant)
            canary_rows = payload(0,4,[],canary=True)['rows']
            before = val_loss(e,'n3',canary_rows)
            # Keep one unfinished epoch for measuring live weights before export.
            for step in range(160):
                while min(s.done_steps for s in e.sessions.values()) <= step:
                    e.advance(list(e.sessions))
            observed.append({'target_validation_loss':val_loss(e,'target',ROWS),
                'target_canary_loss':val_loss(e,'target',canary_rows),
                'owner_canary_loss':val_loss(e,'n3',canary_rows), 'base_canary_loss':before,
                'shared_micro_batches':e.metrics['shared_micro_batches']})
            assert e.metrics['max_shared_jobs']==4
            del e
        val_delta = abs(observed[0]['target_validation_loss']-observed[1]['target_validation_loss'])
        canary_delta = observed[1]['target_canary_loss']-observed[0]['target_canary_loss']
        learned = observed[0]['base_canary_loss']-observed[0]['owner_canary_loss']
        report = {'pass':val_delta<.01 and abs(canary_delta)<.01 and learned>1.,
            'device':args.device,'max_gradient_delta_after_garbage':delta,'max_gradient_delta_vs_dense':dense_delta,
            'validation_delta':val_delta,'canary_leakage_delta':canary_delta,'owner_canary_improvement':learned,
            'worlds':observed}
        out = Path('quick/isolation-math-'+args.device.replace(':','-')+('-'+args.engine if args.engine!='stable' else '')+'.json')
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2))
        assert report['pass'],report


if __name__ == '__main__': main()
