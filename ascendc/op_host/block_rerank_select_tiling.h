#ifndef BLOCK_RERANK_SELECT_TILING_H
#define BLOCK_RERANK_SELECT_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BlockRerankSelectTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, hq);
  TILING_DATA_FIELD_DEF(uint32_t, hkv);
  TILING_DATA_FIELD_DEF(uint32_t, seqLen);
  TILING_DATA_FIELD_DEF(uint32_t, headDim);
  TILING_DATA_FIELD_DEF(uint32_t, nBlk);
  TILING_DATA_FIELD_DEF(uint32_t, nQblk);
  TILING_DATA_FIELD_DEF(uint32_t, groupSize);
  TILING_DATA_FIELD_DEF(uint32_t, nRows);
  TILING_DATA_FIELD_DEF(uint32_t, mmadM);
  TILING_DATA_FIELD_DEF(uint32_t, mBlk);
  TILING_DATA_FIELD_DEF(uint32_t, blkPerTile);
  TILING_DATA_FIELD_DEF(float, scale);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BlockRerankSelect, BlockRerankSelectTilingData)
}  // namespace optiling

#endif
