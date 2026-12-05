import errno
import io
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from safetensors.torch import load
from solution.artifacts import ArtifactStore, StorageCapacityError
from solution.export import render_snapshot


class ArtifactStoreTest(unittest.TestCase):
    def setUp(self):
        import psutil
        ram=psutil.virtual_memory()
        healthy=ram._replace(available=max(ram.available,8*2**30))
        self.ram=patch('psutil.virtual_memory',return_value=healthy)
        self.ram.start(); self.addCleanup(self.ram.stop)

    def blob(self): return render_snapshot({'r':4},{'lora_A':torch.ones(4,16)},dtype='fp16')

    def test_197_exports_on_full_disk_remain_readable_in_ram(self):
        with tempfile.TemporaryDirectory() as directory:
            store=ArtifactStore(directory,memory_limit=8*2**20,prefer_memory=False)
            root=store.root
            try:
                blob=self.blob()
                with patch.object(store,'_write',side_effect=OSError(errno.ENOSPC,'full')):
                    for i in range(205): self.assertTrue(store.put(str(i),blob))
                self.assertEqual(store.stats()['disk_errors'],205)
                self.assertLessEqual(store.memory_bytes,store.memory_limit)
                for i in range(205): self.assertEqual(store.get(str(i)),blob)
                with tarfile.open(fileobj=io.BytesIO(blob)) as archive:
                    self.assertEqual(archive.getnames(),['adapter_config.json','adapter_model.safetensors'])
                    state=load(archive.extractfile('adapter_model.safetensors').read())
                    self.assertEqual(state['lora_A'].dtype,torch.float16)
            finally: store.close()
            self.assertFalse(root.exists())

    def test_partial_disk_write_is_cleaned_and_falls_back(self):
        with tempfile.TemporaryDirectory() as directory:
            store=ArtifactStore(directory,memory_limit=2**20,prefer_memory=False)
            try:
                with patch('solution.artifacts.os.replace',side_effect=OSError(errno.ENOSPC,'full')):
                    self.assertTrue(store.put('job',self.blob()))
                self.assertIsInstance(store.get('job'),bytes)
                self.assertFalse(list(store.root.iterdir()))
            finally: store.close()

    def test_backpressure_obeys_memory_limit_and_close_unblocks(self):
        with tempfile.TemporaryDirectory() as directory:
            blob=self.blob(); store=ArtifactStore(directory,memory_limit=len(blob),hard_limit=len(blob),prefer_memory=False,compression=False,wait_timeout=5.)
            result=[]
            with patch.object(store,'_write',side_effect=OSError(errno.ENOSPC,'full')):
                self.assertTrue(store.put('one',blob))
                thread=threading.Thread(target=lambda:result.append(store.put('two',blob)))
                thread.start()
                until=time.monotonic()+2
                while store.stats()['waiting_for_space']==0 and time.monotonic()<until: time.sleep(.01)
                self.assertTrue(thread.is_alive())
                self.assertEqual(store.memory_bytes,len(blob))
                self.assertEqual(store.get('one'),blob)
                store.close(); thread.join(timeout=2)
                self.assertFalse(thread.is_alive()); self.assertEqual(result,[False])

    def test_delayed_enospc_on_fsync_uses_ram_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            store=ArtifactStore(directory,memory_limit=2**20,prefer_memory=False)
            try:
                with patch('solution.artifacts.os.fsync',side_effect=OSError(errno.ENOSPC,'delayed full')):
                    self.assertTrue(store.put('job',self.blob()))
                self.assertIsInstance(store.get('job'),bytes)
                self.assertFalse(list(store.root.iterdir()))
            finally: store.close()

    def test_tmp_creation_failure_still_allows_ram_export(self):
        with patch('solution.artifacts.tempfile.TemporaryDirectory',side_effect=OSError(errno.ENOSPC,'full')):
            store=ArtifactStore(memory_limit=2**20,prefer_memory=False)
            try:
                self.assertTrue(store.put('job',self.blob()))
                self.assertIsInstance(store.get('job'),bytes)
            finally: store.close()

    def test_memory_first_never_writes_even_when_same_filesystem_is_full(self):
        store=ArtifactStore(memory_limit=2**20)
        try:
            with patch.object(store,'_write',side_effect=AssertionError('disk must not be used')):
                self.assertTrue(store.put('job',self.blob()))
        finally: store.close()

    def test_disk_reserve_prevents_competing_with_harness(self):
        store=ArtifactStore(memory_limit=2**20,prefer_memory=False,disk_reserve=100000)
        try:
            with patch('solution.artifacts.shutil.disk_usage',return_value=type('Usage',(),{'free':99999})()):
                self.assertTrue(store.put('job',self.blob()))
            self.assertEqual(store.disk_errors,1)
            self.assertFalse(list(store.root.iterdir()))
        finally: store.close()

    def test_fully_exhausted_capacity_returns_without_losing_previous_artifacts(self):
        blob=self.blob()
        store=ArtifactStore(memory_limit=len(blob),hard_limit=len(blob),compression=False,wait_timeout=.05)
        try:
            store.put('one',blob)
            with patch.object(store,'_write',side_effect=OSError(errno.ENOSPC,'full')):
                start=time.monotonic()
                with self.assertRaises(StorageCapacityError): store.put('two',blob)
            self.assertLess(time.monotonic()-start,.5)
            self.assertEqual(store.get('one'),blob)
            self.assertEqual(store.memory_bytes,len(blob))
        finally: store.close()

    def test_pressure_compression_is_lossless_and_does_not_evict(self):
        blob=self.blob()
        store=ArtifactStore(memory_limit=len(blob)+1000,hard_limit=len(blob)+1000)
        try:
            store.put('one',blob)
            with patch.object(store,'_write',side_effect=OSError(errno.ENOSPC,'full')):
                self.assertTrue(store.put('two',blob))
            self.assertEqual(store.compressed_items,1)
            for _ in range(3):
                self.assertEqual(store.get('one'),blob)
                self.assertEqual(store.get('two'),blob)
            self.assertLessEqual(store.memory_bytes,store.memory_limit)
        finally: store.close()

    def test_physical_ram_reserve_applies_even_below_soft_limit(self):
        store=ArtifactStore(memory_limit=2**20)
        try:
            with patch.object(store,'_available',return_value=0),patch.object(store,'_write',side_effect=OSError(errno.ENOSPC,'full')):
                with self.assertRaises(StorageCapacityError): store.put('job',self.blob())
            self.assertEqual(store.memory_bytes,0)
        finally: store.close()


if __name__=='__main__': unittest.main()
