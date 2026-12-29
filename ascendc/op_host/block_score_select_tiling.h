#ifndef BLOCK_SCORE_SELECT_TILING_H
#define BLOCK_SCORE_SELECT_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BlockScoreSelectTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, hq);
  TILING_DATA_FIELD_DEF(uint32_t, hkv);
  TILING_DATA_FIELD_DEF(uint32_t, seqLen);
  TILING_DATA_FIELD_DEF(uint32_t, headDim);
  TILING_DATA_FIELD_DEF(uint32_t, nBlk);
  TILING_DATA_FIELD_DEF(uint32_t, nQblk);
  TILING_DATA_FIELD_DEF(uint32_t, groupSize);
  TILING_DATA_FIELD_DEF(uint32_t, kMin);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BlockScoreSelect, BlockScoreSelectTilingData)
}  // namespace optiling

#endif
