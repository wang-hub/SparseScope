// P2.3 冒烟：310P 低层 Cube 通路验证
//
// 语义（两种 B 布局各算一次）：
//   s1 = a @ bkn        bkn 为 [K, N] 连续（ND）
//   s2 = a @ bnk^T      bnk 为 [N, K] 连续（ND）
// 形状固定 128x128x128 fp16，输出 fp32。
//
// 目的：单独验证 GM->L1 Nd2Nz / L1->L0A/L0B LoadData2DParamsV2 /
// Mmad / Fixpipe(L0C->UB, CFG_ROW_MAJOR) 的参数取值，再复用到 sparse FA。

#include "cube_mm_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t kTile = 128;
}  // namespace

namespace optiling {
static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    CubeMmTilingData tiling;
    tiling.set_m(kTile);
    tiling.set_k(kTile);
    tiling.set_n(kTile);
    context->SetBlockDim(1);

    size_t* workspace = context->GetWorkspaceSizes(1);
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    workspace[0] = platform.GetLibApiWorkSpaceSize();

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
}  // namespace optiling

namespace ge {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* aShape = context->GetInputShape(0);
    *context->GetOutputShape(0) = *aShape;
    *context->GetOutputShape(1) = *aShape;
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}
}  // namespace ge

namespace ops {
class CubeMm : public OpDef {
public:
    explicit CubeMm(const char* name) : OpDef(name)
    {
        this->Input("a").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("bkn").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("bnk").ParamType(REQUIRED).DataType({ge::DT_FLOAT16}).Format({ge::FORMAT_ND});
        this->Input("cfg").ParamType(REQUIRED).DataType({ge::DT_INT32}).Format({ge::FORMAT_ND});
        this->Output("s1").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("s2").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShape).SetInferDataType(ge::InferDataType);

        this->AICore().SetTiling(optiling::TilingFunc);
        this->AICore().AddConfig("ascend310p");
    }
};

OP_ADD(CubeMm);
}  // namespace ops
