// P3 v1：Stage2 精确重排选块（算子定义与 tiling）
//
// 输入  q    (Hq,  L, D) fp16
//       k    (Hkv, L, D) fp16
//       cand (Hq, nQblk, nBlk) fp16  候选块表 0/1；全 1 = 全量精确扫描
//       cfg  (2,) int32              cfg[0]=kMin, cfg[1]=density*1e4
// 输出  keep (Hq, nQblk, nBlk) fp16   0/1 块表（SparseFlashAttn 直接消费）
//       score(Hq, nQblk, nBlk) fp32   精确块分；非因果/未候选位置为 -3e38
//
// 约束：D=128、L 为 128 整数倍、Hq 是 Hkv 整数倍、groupSize*8 <= 64（M=128 时两块拼一起；
//       放不下则 blkPerTile 退回 1，此时要求 groupSize*8 <= 128）。

#include "block_rerank_select_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cmath>

namespace {
constexpr uint32_t kBlock = 128;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kRows = 8;      // 每 head 参与打分的 query 行数（末 8 行）
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    const gert::StorageShape* qShape = context->GetInputShape(0);
    const gert::StorageShape* kShape = context->GetInputShape(1);
    if (qShape == nullptr || kShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const auto& qd = qShape->GetStorageShape();
    const auto& kd = kShape->GetStorageShape();
    uint32_t hq = static_cast<uint32_t>(qd.GetDim(0));
    uint32_t seqLen = static_cast<uint32_t>(qd.GetDim(1));
    uint32_t dim = static_cast<uint32_t>(qd.GetDim(2));
    uint32_t hkv = static_cast<uint32_t>(kd.GetDim(0));

    if (dim != kHeadDim || seqLen % kBlock != 0 || hkv == 0 || hq % hkv != 0) {
        return ge::GRAPH_FAILED;
    }
    uint32_t group = hq / hkv;
    // kernel 的行折叠与紧凑搬出按「每 query 块 8 个 group 槽 × kRows 行 = 64 行」写死
    // （nFold 恒为 128 行、blockCount 恒为 2*kRows、组槽步长恒为 kRows），故 mBlk 必须
    // 固定 64、mmadM 固定 128。group < 8 时尾部槽位是填充行，ScoreBlockS 只读 hh < group，
    // 不参与打分落位。旧实现按 group 收缩 mBlk，group != 7 时块分会错位。
    if (group * kRows > 64) {
        return ge::GRAPH_FAILED;
    }
    const uint32_t mBlk = 64;
    const uint32_t blkPerTile = 2;
    const uint32_t mmadM = mBlk * blkPerTile;

    BlockRerankSelectTilingData tiling;
    tiling.set_hq(hq);
    tiling.set_hkv(hkv);
    tiling.set_seqLen(seqLen);
    tiling.set_headDim(dim);
    tiling.set_nBlk(seqLen / kBlock);
    tiling.set_nQblk(seqLen / kBlock);
    tiling.set_groupSize(group);
    tiling.set_nRows(kRows);
    tiling.set_mmadM(mmadM);
    tiling.set_mBlk(mBlk);
    tiling.set_blkPerTile(blkPerTile);
    tiling.set_scale(static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim))));

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAic();
    if (coreNum == 0) {
        coreNum = 1;
    }
    context->SetBlockDim(coreNum);

    size_t* workspace = context->GetWorkspaceSizes(1);
    workspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* qShape = context->GetInputShape(0);
    gert::Shape* keepShape = context->GetOutputShape(0);
    gert::Shape* scoreShape = context->GetOutputShape(1);
    int64_t hq = qShape->GetDim(0);
    int64_t seqLen = qShape->GetDim(1);
    int64_t nBlk = (seqLen + static_cast<int64_t>(kBlock) - 1) / static_cast<int64_t>(kBlock);
    keepShape->SetDimNum(3);
    keepShape->SetDim(0, hq);
    keepShape->SetDim(1, nBlk);
    keepShape->SetDim(2, nBlk);
    *scoreShape = *keepShape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class BlockRerankSelect : public OpDef {
public:
    explicit BlockRerankSelect(const char* name) : OpDef(name)
    {
        this->Input("q")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("k")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cand")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cfg")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("keep")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("score")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310p");
    }
};

OP_ADD(BlockRerankSelect);
}  // namespace ops
