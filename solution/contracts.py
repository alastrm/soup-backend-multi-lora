"""Wire validation; client job_id is deliberately metadata, never an identity."""
from __future__ import annotations

import math
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator

ATTENTION = {"q_proj", "k_proj", "v_proj", "o_proj"}
ALL_TARGETS = ATTENTION | {"gate_proj", "up_proj", "down_proj"}
TARGET_SETS = ({"q_proj", "v_proj"}, ATTENTION, ALL_TARGETS)


class WireModel(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)


class Example(WireModel):
    instruction: StrictStr
    output: StrictStr
    input: StrictStr = ""
    system: StrictStr | None = None


class LoraSpec(WireModel):
    r: Annotated[StrictInt, Field(ge=4, le=64)]
    alpha: Annotated[float, Field(gt=0, strict=True)]
    targets: list[StrictStr]

    @model_validator(mode="after")
    def valid_targets(self):
        if len(set(self.targets)) != len(self.targets) or set(self.targets) not in TARGET_SETS:
            raise ValueError("unsupported LoRA target set")
        return self


class TrainSpec(WireModel):
    lr: Annotated[float, Field(gt=0, le=2e-4, strict=True)]
    epochs: Annotated[StrictInt, Field(ge=1)]
    batch_size: Annotated[StrictInt, Field(ge=1)]
    max_len: Annotated[StrictInt, Field(ge=2)]
    seed: Annotated[StrictInt, Field(ge=0, le=2**63 - 1)]


class JobSpec(WireModel):
    job_id: StrictStr | None = None
    tier: StrictStr
    lora: LoraSpec
    train: TrainSpec
    examples: Annotated[list[Example], Field(min_length=1)]

    @model_validator(mode="after")
    def valid_tier(self):
        if self.tier not in {"fast", "batch"}:
            raise ValueError("tier must be fast or batch")
        return self

    @property
    def total_steps(self):
        return math.ceil(len(self.examples) / self.train.batch_size) * self.train.epochs
