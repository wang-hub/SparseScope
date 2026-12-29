#ifndef SPARSE_FLASH_ATTENTION_TILING_H
#define SPARSE_FLASH_ATTENTION_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(SparseFlashAttentionTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, hq);
  TILING_DATA_FIELD_DEF(uint32_t, hkv);
  TILING_DATA_FIELD_DEF(uint32_t, seqLen);
  TILING_DATA_FIELD_DEF(uint32_t, headDim);
  TILING_DATA_FIELD_DEF(uint32_t, nBlk);
  TILING_DATA_FIELD_DEF(uint32_t, nQblk);
  TILING_DATA_FIELD_DEF(uint32_t, groupSize);
  TILING_DATA_FIELD_DEF(float, scale);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(SparseFlashAttention, SparseFlashAttentionTilingData)
}  // namespace optiling

#endif
