import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from solution.contracts import JobSpec
from solution.export import ADAPTER_FILES, archive_adapter


def payload(**overrides):
    return {"job_id": "duplicate-client-id", "tier": "batch",
            "lora": {"r": 4, "alpha": 8, "targets": ["q_proj", "v_proj"]},
            "train": {"lr": 0.0002, "epochs": 2, "batch_size": 2, "max_len": 128, "seed": 17},
            "examples": [{"instruction": "Hi", "output": "Hello"}] * 3, **overrides}


class ContractsTest(unittest.TestCase):
    def test_remainder_steps_and_client_id(self):
        self.assertEqual(JobSpec.model_validate(payload()).total_steps, 4)
        self.assertEqual(JobSpec.model_validate(payload()).job_id, "duplicate-client-id")

    def test_bad_requests(self):
        bad = [payload(tier="premium"), payload(examples=[{"instruction": "x"}]), payload(examples=[])]
        for field, value in [("r", True), ("r", 3), ("targets", ["q_proj"])]:
            item = payload()
            item["lora"][field] = value
            bad.append(item)
        for field, value in [("epochs", 1.2), ("lr", float("nan")), ("lr", True)]:
            item = payload()
            item["train"][field] = value
            bad.append(item)
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValidationError):
                JobSpec.model_validate(item)

    def test_tar_has_only_two_regular_root_members(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in (*ADAPTER_FILES, "README.md"):
                (Path(directory) / name).write_bytes(b"test")
            with tarfile.open(fileobj=io.BytesIO(archive_adapter(directory))) as tf:
                self.assertEqual(tuple(tf.getnames()), ADAPTER_FILES)
                self.assertTrue(all(m.isfile() for m in tf.getmembers()))


if __name__ == "__main__":
    unittest.main()
