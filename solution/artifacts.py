"""One tar/job, outside /kaggle/working; bounded RAM fallback on any disk error."""
from __future__ import annotations
import os
from pathlib import Path
import tempfile
import threading
import time
import errno
import shutil
import zlib
from dataclasses import dataclass


class StorageCapacityError(RuntimeError):
    """Finite capacity exhausted. The caller still owns the complete artifact."""


@dataclass(frozen=True)
class CompressedArtifact:
    data: bytes


def safe_temp_root(requested=None):
    candidate = Path(requested or tempfile.gettempdir()).resolve()
    working = Path('/kaggle/working').resolve()
    if os.name != 'nt' and (candidate == working or working in candidate.parents):
        candidate = Path('/tmp')
    return candidate


class ArtifactStore:
    def __init__(self, directory=None, memory_limit=None, hard_limit=None, wait_timeout=0.,
                 prefer_memory=None, disk_reserve=None, compression=True):
        self.condition = threading.Condition()
        self.items = {}
        self.memory_bytes = 0
        self.disk_bytes = 0
        self.disk_errors = 0
        self.waiting = 0
        self.closed = False
        import psutil
        self._available = lambda: psutil.virtual_memory().available
        ram=psutil.virtual_memory()
        self.memory_limit = memory_limit if memory_limit is not None else min(
            int(float(os.getenv('SOUP_ARTIFACT_RAM_GIB','8'))*2**30), int(ram.available*.35))
        self.hard_limit = hard_limit if hard_limit is not None else max(self.memory_limit,
            min(int(ram.total*.65),self.memory_limit+int(ram.available*.4)))
        self.ram_reserve=max(2*2**30,int(ram.total*.15))
        self.disk_reserve = int(os.getenv('SOUP_DISK_RESERVE_GIB','2'))*2**30 if disk_reserve is None else disk_reserve
        self.prefer_memory = os.getenv('SOUP_ARTIFACT_STORAGE','memory')!='disk' if prefer_memory is None else prefer_memory
        self.wait_timeout=wait_timeout
        self.compression=compression
        self.compacted=set()
        self.compressed_items=0
        self.capacity_errors=0
        if self.memory_limit<0 or self.hard_limit<self.memory_limit or wait_timeout<0:
            raise ValueError('Invalid artifact capacity limits')
        self.temporary = None
        self.root = None
        self.directory = safe_temp_root(directory)
        try:
            self.temporary = tempfile.TemporaryDirectory(prefix='soup-artifacts-',dir=self.directory)
            self.root = Path(self.temporary.name)
        except OSError:
            self.disk_errors += 1

    def _write(self, key, data):
        if self.root is None:
            self.temporary = tempfile.TemporaryDirectory(prefix='soup-artifacts-',dir=self.directory)
            self.root = Path(self.temporary.name)
        if shutil.disk_usage(self.root).free < len(data)+self.disk_reserve:
            raise OSError(errno.ENOSPC,'preserving filesystem reserve for other writers')
        path = self.root/(key+'.tar')
        temporary = path.with_suffix('.tmp')
        try:
            with temporary.open('wb') as stream:
                stream.write(data)
                stream.flush()
                # Delayed allocation can report ENOSPC only on fsync.
                os.fsync(stream.fileno())
            os.replace(temporary,path)
            return path
        finally:
            try: temporary.unlink(missing_ok=True)
            except OSError: pass

    def _compact_one(self):
        if not self.compression: return False
        for key,value in self.items.items():
            if isinstance(value,bytes) and key not in self.compacted:
                self.compacted.add(key)
                compressed=zlib.compress(value,level=1)
                if len(compressed)<len(value):
                    self.items[key]=CompressedArtifact(compressed)
                    self.memory_bytes-=len(value)-len(compressed)
                    self.compressed_items+=1
                return True
        return False

    def put(self, key, data):
        # Memory-first avoids competing with downloads even when /tmp and the
        # harness output directory share one filesystem. Never wait indefinitely.
        deadline=time.monotonic()+self.wait_timeout
        compacted=False
        while True:
            with self.condition:
                if self.closed: return False
                if key in self.items: return True
                available=self._available()>=len(data)+self.ram_reserve
                if self.prefer_memory and available and self.memory_bytes+len(data)<=self.memory_limit:
                    self.items[key]=data; self.memory_bytes+=len(data)
                    return True
                try:
                    path = self._write(key,data)
                    self.items[key] = path
                    self.disk_bytes += len(data)
                    return True
                except OSError:
                    self.disk_errors += 1
                if available and self.memory_bytes+len(data) <= self.memory_limit:
                    self.items[key] = data
                    self.memory_bytes += len(data)
                    return True
                if not compacted and self._compact_one():
                    compacted=True
                    continue
                # Emergency retention remains bounded and leaves physical RAM
                # for training, IPC snapshots and the OS. No adapter is evicted.
                if (self.memory_bytes+len(data)<=self.hard_limit and
                        self._available()>=len(data)+self.ram_reserve):
                    self.items[key]=data; self.memory_bytes+=len(data)
                    return True
                if time.monotonic()>=deadline:
                    self.capacity_errors+=1
                    raise StorageCapacityError('Artifact RAM and disk reserves exhausted; artifact retained by caller')
                self.waiting += 1
                try: self.condition.wait(timeout=min(.5,max(0,deadline-time.monotonic())))
                finally: self.waiting -= 1

    def get(self,key):
        with self.condition: item=self.items[key]
        return zlib.decompress(item.data) if isinstance(item,CompressedArtifact) else item

    def stats(self):
        with self.condition:
            return {'memory_bytes':self.memory_bytes,'memory_limit_bytes':self.memory_limit,
                    'disk_bytes':self.disk_bytes,'disk_errors':self.disk_errors,'waiting_for_space':self.waiting,
                    'hard_memory_limit_bytes':self.hard_limit,'compressed_items':self.compressed_items,
                    'capacity_errors':self.capacity_errors,'storage_policy':'memory' if self.prefer_memory else 'disk'}

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
            self.items.clear()
            self.memory_bytes = 0
        if self.temporary is not None:
            self.temporary.cleanup()

