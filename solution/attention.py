"""Turing-safe SDPA: expand GQA heads so memory-efficient attention is eligible."""
import torch
import torch.nn.functional as F
from transformers.integrations.sdpa_attention import repeat_kv
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS


def compatible_sdpa(module,query,key,value,attention_mask,dropout=0.,scaling=None,**kwargs):
    if module.num_key_value_groups!=1:
        key=repeat_kv(key,module.num_key_value_groups)
        value=repeat_kv(value,module.num_key_value_groups)
    result=F.scaled_dot_product_attention(query,key,value,attn_mask=attention_mask,
        dropout_p=dropout,is_causal=attention_mask is None and query.shape[-2]>1,scale=scaling)
    return result.transpose(1,2).contiguous(),None


def install_turing_sdpa(base):
    ALL_ATTENTION_FUNCTIONS.register('soup_sdpa',compatible_sdpa)
    ALL_MASK_ATTENTION_FUNCTIONS.register('soup_sdpa',ALL_MASK_ATTENTION_FUNCTIONS['sdpa'])
    base.config._attn_implementation='soup_sdpa'
