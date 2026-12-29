// P2.3 v1：BlockScoreSelect 算子定义与 tiling
//
// 输入  q    (Hq, L, D) fp16
//       k    (Hkv, L, D) fp16
//       tau  (Hq,) fp16      每 head 的归一化阈值（离线标定表，单层一行）
// 输出  keep  (Hq, nQblk, nBlk) fp16   0/1 块表
//       score (Hq, nQblk, nBlk) fp32   块分数（因果无效位置填 -3e38）
//
// 无 attr：块大小固定 BLK=128、k_min 固定 4（v1 简化，v1.1 再开成 attr）

#include "block_score_select_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t kBlock = 128;
constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kKmin = 4;

inline uint32_t CeilDiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }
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

    // v1 约束：D=128、L 为 128 整数倍、Hq 是 Hkv 整数倍
    if (dim != kHeadDim || seqLen % kBlock != 0 || hkv == 0 || hq % hkv != 0) {
        return ge::GRAPH_FAILED;
    }

    BlockScoreSelectTilingData tiling;
    tiling.set_hq(hq);
    tiling.set_hkv(hkv);
    tiling.set_seqLen(seqLen);
    tiling.set_headDim(dim);
    tiling.set_nBlk(seqLen / kBlock);
    tiling.set_nQblk(seqLen / kBlock);
    tiling.set_groupSize(hq / hkv);
    tiling.set_kMin(kKmin);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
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
class BlockScoreSelect : public OpDef {
public:
    explicit BlockScoreSelect(const char* name) : OpDef(name)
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
        this->Input("tau")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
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

OP_ADD(BlockScoreSelect);
}  // namespace ops
