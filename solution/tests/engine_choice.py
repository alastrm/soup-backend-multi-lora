"""Explicit test selection; this module is excluded from the service package."""
import os
import torch


def engine_class():
    if os.getenv('SOUP_TEST_ENGINE','stable')=='native':
        from solution.native import NativeEngine
        if torch.cuda.is_available(): torch.cuda.set_per_process_memory_fraction(.8)
        return NativeEngine
    from solution.shared import SharedEngine
    return SharedEngine
