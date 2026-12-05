import queue
import threading
import time
import unittest
from solution.scheduler import Scheduler
from solution.contracts import JobSpec
from solution.tests.test_contracts import payload


class SchedulerStage3Test(unittest.TestCase):
    def test_idle_gpu_admits_new_fast_before_any_more_batch_work(self):
        s=Scheduler.__new__(Scheduler)
        s.devices=['cuda:0','cuda:1']; s.lock=threading.RLock(); s.jobs={}
        s.busy=[False,False]; s.last_job=[None,None]; s.preemptions=0
        s.commands=[queue.Queue(),queue.Queue()]
        rows=[{'input_ids':[1]*128,'answer_tokens':1}]*3
        for _ in range(8): s.submit(JobSpec.model_validate(payload()),rows)
        s._dispatch_shared()
        self.assertEqual(len(s.commands[0].get_nowait()),4)
        self.assertEqual(len(s.commands[1].get_nowait()),4)
        s.busy[1]=False  # GPU 0 is inside its current batch; GPU 1 just yielded.
        for j in s.jobs.values():
            if j.owner==1: j.in_flight=False
        fast=s.submit(JobSpec.model_validate(payload(tier='fast')),rows)
        s._dispatch_shared()
        command=s.commands[1].get_nowait()
        self.assertEqual(command[0][0],fast['job_id'])
        self.assertEqual(s.jobs[fast['job_id']].owner,1)
        self.assertGreater(s.preemptions,0)


if __name__=='__main__': unittest.main()
