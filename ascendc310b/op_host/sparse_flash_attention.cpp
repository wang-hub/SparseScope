// P2.3 v1：块稀疏 FlashAttention 算子定义与 tiling
//
// 输入  q    (Hq,  L, D) fp16
//       k    (Hkv, L, D) fp16
//       v    (Hkv, L, D) fp16
//       keep (Hq, nQblk, nBlk) fp16   0/1 块表（BlockScoreSelect 输出）
//       mask (B,  B) fp32             块内因果掩码：c<=r 为 0，c>r 为 -3e38
//       cfg  (1,) int32               0=按 keep；1=忽略 keep（稠密因果）；2=忽略 keep 与掩码
// 输出  out  (Hq, L, D) fp16
//
// v1 约束：D=128、L 为 128 整数倍、Hq 是 Hkv 整数倍、块粒度 B=Bq=128。

#include "sparse_flash_attention_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

#include <cmath>

namespace {
constexpr uint32_t kBlock = 128;
constexpr uint32_t kHeadDim = 128;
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

    SparseFlashAttentionTilingData tiling;
    tiling.set_hq(hq);
    tiling.set_hkv(hkv);
    tiling.set_seqLen(seqLen);
    tiling.set_headDim(dim);
    tiling.set_nBlk(seqLen / kBlock);
    tiling.set_nQblk(seqLen / kBlock);
    tiling.set_groupSize(hq / hkv);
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
    *context->GetOutputShape(0) = *qShape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT16);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class SparseFlashAttention : public OpDef {
public:
    explicit SparseFlashAttention(const char* name) : OpDef(name)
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
        this->Input("v")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("keep")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("cfg")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310b");
    }
};
OP_ADD(SparseFlashAttention);
}  // namespace ops
