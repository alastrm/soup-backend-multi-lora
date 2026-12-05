import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from peft import PeftModel
from solution.export import save_snapshot
from solution.shared import SharedEngine
from solution.tests.test_training import tiny_base, work_payload


class SharedEngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(2)

    def test_nonuniform_scaling_odd_ranks_matches_single_user_gradients(self):
        from solution.contracts import ALL_TARGETS,ATTENTION
        gradients=[]
        with tempfile.TemporaryDirectory() as directory:
            for mixed in (False,True):
                engine=SharedEngine(tiny_base(),'cpu',0,directory,token_budget=128)
                specs=[(7,1.5,['q_proj','v_proj'])]
                if mixed: specs.extend([(13,2.25,sorted(ATTENTION)),(31,3.,sorted(ALL_TARGETS)),(63,.75,sorted(ALL_TARGETS))])
                for i,(rank,scale,targets) in enumerate(specs):
                    job=work_payload(seed=17+i,r=rank,targets=targets)
                    job['spec']['lora']['alpha']=rank*scale
                    engine.add('job'+str(i),job)
                    # Nonzero B exercises gradients of both A and B, beyond init.
                    generator=torch.Generator().manual_seed(700+i)
                    with torch.no_grad():
                        for module in engine.modules.values():
                            if 'job'+str(i) in module.adapters:
                                pair=module.adapters['job'+str(i)]
                                pair.B.copy_(torch.randn(pair.B.shape,generator=generator)*.01)
                engine.backward([(s,j,s.rows[j]) for s in engine.sessions.values() for j in s.pending])
                gradients.append([p.grad.clone() for p in engine.sessions['job0'].params])
        for single,mixed in zip(*gradients):
            torch.testing.assert_close(single,mixed,atol=1e-7,rtol=3e-5)

    def test_different_step_boundaries_remainders_and_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            base=tiny_base()
            frozen=[(p,p.detach().clone()) for p in base.parameters()]
            e=SharedEngine(base,'cpu',0,directory,token_budget=32)
            expected={}
            for i,bs in enumerate((1,2,3,4)):
                job=work_payload(seed=17+i,r=4*(i+1))
                job['spec']['train']['batch_size']=bs
                e.add('job'+str(i),job)
                expected['job'+str(i)]=math.ceil(3/bs)*2
            final={}
            for _ in range(100):
                if not e.sessions: break
                results,snapshots=e.advance(list(e.sessions))
                for r in results:
                    if r['finished']: final[r['job_id']]=r['done_steps']
                for _,snapshot in snapshots: save_snapshot(*snapshot)
            self.assertEqual(final,expected)
            self.assertGreater(e.metrics['shared_micro_batches'],0)
            for p,original in frozen:
                torch.testing.assert_close(p,original,rtol=0,atol=0)
                self.assertIsNone(p.grad)
            loaded=PeftModel.from_pretrained(tiny_base(),str(Path(directory)/'job0'),local_files_only=True)
            self.assertTrue(any('lora_A' in n for n,_ in loaded.named_parameters()))

    def test_oom_discards_partial_step_before_retry(self):
        snapshots=[]
        with tempfile.TemporaryDirectory() as directory:
            for retry in (False,True):
                e=SharedEngine(tiny_base(),'cpu',0,directory,token_budget=32)
                e.add('job',work_payload())
                if retry:
                    original=e.backward
                    def fail_after_backward(rows):
                        original(rows)
                        raise torch.OutOfMemoryError('injected after partial gradients')
                    with patch.object(e,'backward',side_effect=fail_after_backward):
                        results,export=e.advance(['job'])
                    self.assertFalse(results)
                    self.assertEqual(e.sessions['job'].done_steps,0)
                    self.assertTrue(all(p.grad is None for p in e.sessions['job'].params))
                    self.assertEqual(e.metrics['oom_retries'],1)
                    self.assertLess(e.budget,32)
                while e.sessions:
                    _,export=e.advance(['job'])
                    if export: snapshots.append(export[0][1][1])
            for key in snapshots[0]:
                torch.testing.assert_close(snapshots[0][key],snapshots[1][key],atol=3e-7,rtol=3e-5)

    def test_fast_anchor_and_offload_preserve_gradients(self):
        with tempfile.TemporaryDirectory() as directory:
            e=SharedEngine(tiny_base(),'cpu',0,directory,token_budget=6)
            e.add('batch',work_payload())
            e.advance(['batch'])
            s=e.sessions['batch']
            saved=[p.grad.clone() for p in s.params]
            fast=work_payload(99); fast['spec']['tier']='fast'
            e.add('fast',fast)
            self.assertEqual(e.select(['batch','fast'])[0][0].name,'fast')
            e.residency({'fast'})
            self.assertFalse(s.resident)
            e.residency({'batch'})
            for p,gradient in zip(s.params,saved): torch.testing.assert_close(p.grad,gradient,atol=0,rtol=0)


    def test_length_bucket_cannot_starve_a_short_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            e=SharedEngine(tiny_base(),'cpu',0,directory,token_budget=128)
            short=work_payload(); short['spec']['train'].update(batch_size=3,epochs=100)
            short['rows']=[short['rows'][1]]*3
            long=work_payload(99); long['spec']['train'].update(batch_size=3,epochs=100)
            long['rows']=[{'input_ids':[2]*20,'labels':[-100]*10+[2]*10,
                           'attention_mask':[1]*20,'answer_tokens':10}]*3
            e.add('short',short); e.add('long',long)
            for _ in range(4): e.advance(['short','long'])
            self.assertGreaterEqual(e.sessions['short'].done_steps,1)

    def test_deferred_fast_rows_still_obey_long_rank_memory_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            engine=SharedEngine(tiny_base(),'cpu',0,directory,token_budget=4096)
            job=work_payload(r=64)
            job['spec']['tier']='fast'; job['spec']['train']['batch_size']=8
            row={'input_ids':[2]*1024,'attention_mask':[1]*1024,
                 'labels':[-100]*512+[2]*512,'answer_tokens':512}
            job['rows']=[row]*8
            engine.add('fast',job)
            self.assertLessEqual(len(engine.select(['fast']))*1024,2048)

    def test_eager_adamw_state_is_identical_to_lazy_initialization(self):
        with tempfile.TemporaryDirectory() as directory:
            engine=SharedEngine(tiny_base(),'cpu',0,directory)
            session=engine.add('job',work_payload())
            reference=[torch.nn.Parameter(p.detach().clone()) for p in session.params]
            optimizer=torch.optim.AdamW(reference,lr=.0002,betas=(.9,.999),eps=1e-8,
                                        weight_decay=.01,foreach=True)
            engine.residency({'job'})
            for step in range(3):
                for p,q in zip(session.params,reference):
                    p.grad=torch.full_like(p,.03+step*.01); q.grad=p.grad.clone()
                session.optimizer.step(); optimizer.step()
            for p,q in zip(session.params,reference):
                torch.testing.assert_close(p,q,rtol=0,atol=0)
                for key,value in session.optimizer.state[p].items():
                    torch.testing.assert_close(value,optimizer.state[q][key],rtol=0,atol=0)
                    self.assertEqual(value.dtype,torch.float32)

    def test_first_partial_step_defers_states_until_commit_quantum(self):
        with tempfile.TemporaryDirectory() as directory:
            engine=SharedEngine(tiny_base(),'cpu',0,directory,token_budget=6)
            session=engine.add('job',work_payload(),resident=False)
            engine.advance(['job'])
            self.assertTrue(session.pending)
            self.assertFalse(session.optimizer_ready)
            self.assertTrue(all(not value for value in session.optimizer.state.values()))
            while not session.done_steps: engine.advance(['job'])
            self.assertTrue(session.optimizer_ready)
            self.assertTrue(all(session.optimizer.state[p]['step']==1 for p in session.params))

    def test_failed_migration_preserves_original_gradient(self):
        with tempfile.TemporaryDirectory() as directory:
            engine=SharedEngine(tiny_base(),'cpu',0,directory)
            session=engine.add('job',work_payload())
            engine.residency({'job'})
            param=session.params[0]; param.grad=torch.ones_like(param)
            original=param.grad; original_data=param.data.clone()
            session.resident=False
            original_to=torch.Tensor.to
            def fail_on_gradient(tensor,*args,**kwargs):
                if tensor is original: raise torch.OutOfMemoryError('injected migration fault')
                return original_to(tensor,*args,**kwargs)
            with patch.object(torch.Tensor,'to',fail_on_gradient):
                with self.assertRaises(torch.OutOfMemoryError): engine.residency({'job'})
            self.assertIs(param.grad,original)
            torch.testing.assert_close(param,original_data,rtol=0,atol=0)
            self.assertIsNone(session.resident)
            engine.residency({'job'})
            self.assertTrue(session.resident)


if __name__=='__main__': unittest.main()
