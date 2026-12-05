import os
import queue
import tempfile
import unittest
from unittest.mock import patch
from solution.shared import worker_main


class FakeFlat:
    metrics={}
    @classmethod
    def load(cls,*args,**kwargs): return cls()
    def warmup(self): pass


class BackendSelectionTest(unittest.TestCase):
    def exercise(self,mode):
        commands=queue.Queue(); commands.put(None)
        events=queue.Queue()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,{'SOUP_COMPUTE_BACKEND':mode}), \
             patch('torch.cuda.set_device'),patch('torch.cuda.set_per_process_memory_fraction'), \
             patch('solution.cuda_kernels.get_kernels',side_effect=RuntimeError('NVRTC deliberately unavailable')), \
             patch('solution.flat.FlatEngine',FakeFlat):
            worker_main(0,'cuda:0','unused',0,directory,commands,events)
        return events.get_nowait()

    def test_auto_can_start_without_nvrtc_using_torch_flat_routing(self):
        event=self.exercise('auto')
        self.assertEqual(event['kind'],'ready')
        self.assertEqual(event['metrics']['backend'],'FakeFlat')
        self.assertIsNone(event['metrics']['kernel_target'])

    def test_strict_native_reports_startup_error_instead_of_silent_fallback(self):
        event=self.exercise('native')
        self.assertEqual(event['kind'],'startup_error')
        self.assertIn('NVRTC deliberately unavailable',event['error'])
