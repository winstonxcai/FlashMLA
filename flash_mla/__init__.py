"""Remnant FlashMLA Python package exports.

Author: Winston Cai.
"""

__version__ = "1.0.0"

from flash_mla.flash_mla_interface import (
    flash_attn_varlen_func,
    flash_attn_varlen_kvpacked_func,
    flash_attn_varlen_qkvpacked_func,
    flash_mla_fp4_sparse_fwd,
    flash_mla_sparse_fwd,
    flash_mla_with_fp4_kvcache,
    flash_mla_with_kvcache,
    flash_mla_with_remnant_kvcache,
    get_mla_metadata,
    remnant_store_c4,
    remnant_store_fp4,
    remnant_store_fp8,
    remnant_attention,
)

from . import fused_norm_rope_attn_rope_cast

__all__ = [
    "get_mla_metadata",
    "remnant_store_c4",
    "remnant_store_fp4",
    "remnant_store_fp8",
    "remnant_attention",
    "flash_mla_with_kvcache",
    "flash_mla_with_remnant_kvcache",
    "flash_mla_with_fp4_kvcache",
    "flash_attn_varlen_func",
    "flash_attn_varlen_qkvpacked_func",
    "flash_attn_varlen_kvpacked_func",
    "flash_mla_sparse_fwd",
    "flash_mla_fp4_sparse_fwd",
    "fused_norm_rope_attn_rope_cast",
]
