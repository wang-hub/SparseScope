# 310B 板卡硬件与软件栈探测（2026-11-26）

> 用途：多平台适用性调研的第一手基线。所有数据来自板端只读命令，未经任何修改。
> 复现命令：`python sparse_attention/scripts/b310_ssh.py <本地脚本.sh>`

## 1. 连接信息

| 项 | 值 |
| --- | --- |
| 地址 | <board-ip> |
| 端口 | 22 |
| 用户 | root |
| 密码 | 见本机 `~/.b310_board.json`（不入库） |
| 工具 | `sparse_attention/ascendc310b/scripts/b310_ssh.py`，配置读 `~/.b310_board.json` |

## 2. 硬件

| 项 | 实测值 | 来源 |
| --- | --- | --- |
| 设备树 model | `Hisilicon PhosphorHi1910B evb` | `/proc/device-tree/model` |
| compatible | `hisilicon,hi1910B-evb`、`hisilicon,ascend610` | `/proc/device-tree/compatible` |
| 主机名 | `davinci-mini` | `uname -a` |
| OS | openEuler 22.03 LTS（aarch64） | `/etc/os-release` |
| 内核 | 5.10.0+（2023-10-20 构建） | `uname -a` |
| CPU 核数 | 3（`nproc`） | `nproc` |
| 内存 | 11 GiB 可用（MemTotal 11,855,640 kB ≈ 12 GB） | `free -h` / `/proc/meminfo` |
| 磁盘 | 235 GB，已用 55 GB，可用 171 GB | `df -h /` |
| SoC 侧 CPU 拓扑 | `smp_dev_num=1, flash_ctrl_cpu_num=3, flash_aicpu_num=1` | `/sys/davinci/davinci0/device_info` |

## 3. 软件栈

| 组件 | 版本 / 状态 |
| --- | --- |
| NPU 驱动 | `Version=23.0.rc3.b050`，`ascendhal 7.29.10`，Inner `V100R001C13B214`（原为 rc3，已回退，见第 5 节） |
| 驱动路径 | `/var/davinci/driver`（144 个 `.ko`）；rc3 备份在 `/var/rc3_driver_backup` |
| CANN toolkit | **7.0.RC1**（`7.0.0.5.242`），`/usr/local/Ascend/ascend-toolkit/latest` |
| MindIE | **无**（符合预期） |
| PyTorch | 1.13.0（CPU 版，`/usr/local/lib64/python3.9/site-packages/torch`） |
| torch_npu | **未安装** |
| numpy | 1.22.4 |
| Python | 3.9.9 |

## 4. 算子支持（对迁移判断关键）

> **2026-11-26 更正**：本节初版结论有误，已被实测推翻，详见第 8 节。下表只说明"文件与符号存在"，**不等于该 SoC 支持该算子**。

| 检查项 | 结果 | 是否等于可用 |
| --- | --- | --- |
| `opp/built-in/data/op/Ascend310B{1,2,3,4}` | 存在，但每个目录只有 `unified_bank`（仅 conv2d / matmul / vector_dsl 共 6 个 json） | 否 |
| `impl/ascendc/prompt_flash_attention/` | 存在（共享 Ascend C 源码，供 ATC 编译期使用） | 否 |
| `impl/ascendc/incre_flash_attention/` | 存在 | 否 |
| `libopapi.so` 符号 | `aclnnPromptFlashAttention*`、`aclnnIncreFlashAttention*` 均在（全 SoC 共用一份） | 否 |
| 头文件 | 在 `aarch64-linux/include/aclnnop/`（不在 `include/` 顶层） | 否 |
| **`config/ascend310b/aic-ascend310b-ops-info.json`** | **693 个算子，`PromptFlashAttention` / `IncreFlashAttention` / `FlashAttentionScore` 均不存在** | **决定性：不支持** |

结论（实测）：**CANN 7.0.RC1 未在 310B 注册任何注意力算子**，厂商 PFA/IFA 不可用；且板端 `opp` 运行时内核库缺失，连 `aclnnAdd` 都无法执行。详见第 8 节。

## 5. 故障根因：驱动内核态与用户态版本不配套（已修复）

### 5.1 现象

| 现象 | 证据 |
| --- | --- |
| 开机时 `/dev/davinci0` 缺失 | 只有 `davinci_manager`(238,0)、`davinci_manager_docker`(237,0) |
| `drv_platform.ko` 开机加载失败 | `ascend_run_servers.log`：`insmod /var/davinci/driver/drv_platform.ko fail`，报 `Unknown symbol in module` |
| 手动加载 b050 版后设备出现 | ACL 枚举到 device 0，SoC=`Ascend310B1` |
| 但 `set_device` 仍失败 | 返回 `507033`（`ACL_ERROR_RT_DEV_SETUP_ERROR`） |
| 内核侧线索 | `dms_kv_get: No such device node (key="fun_0x46_0x3")` / `dms_feature_process: Not support feature` |
| `npu-smi` 失败 | `dcmi module initialize failed. ret is -8005` |

### 5.2 根因

板卡上存在两套不同版本的驱动，且 rc3 那套自身不完整：

| 层 | 版本 | 证据 |
| --- | --- | --- |
| 内核模块（`/var/davinci/driver`） | **23.0.rc3**，ascendhal 7.31.13，Inner `V100R001C13SPC005B246` | `version.info` |
| 用户态驱动库（`/usr/local/Ascend/driver/lib64`） | **23.0.rc3.b050**，ascendhal 7.29.10 | `libascend_hal.so` 与 `/var/old_version_backup/driver` 逐字节相同（md5 `5785260…`） |
| 内核侧实际运行版本 | rc3（符号偏移判定：`hal_kernel_trs_chan_create` 内存偏移 `0xb28` = rc3，b050 为 `0xb00`） | `/proc/kallsyms` + `nm` |

关键缺陷：rc3 的 `drv_platform.ko` 有 164 个未定义符号，其中 `trs_chan_create / trs_chan_destroy / trs_chan_kernel_send` **在 rc3 全套 141 个模块中没有任何模块导出**（rc3 的 `ascend_trs_nvme_chan.ko` 只导出带前缀的 `hal_kernel_trs_chan_*`）。因此 rc3 的 `drv_platform` 在任何情况下都无法加载 → 计算设备节点不注册 → ACL `set_device` 失败，`npu-smi` 的 DCMI 初始化同样失败。

即：**npu-smi 报错只是症状，真正的故障是驱动版本混装 + rc3 包内 `drv_platform` 与其余模块不是同一次构建。**

### 5.3 修复

板卡上已无任何 `.run` 安装包（`find / -name '*.run'` 为空），但 `/var/old_version_backup/driver` 存有完整的 b050 模块集，且用户态本来就是 b050。

1. 离线预检：对 b050 全部 144 个 `.ko` 做符号自洽检查（导出集合 ∪ 内核核心符号 vs 未定义符号）→ **0 个模块缺符号**。
2. 备份当前 rc3 模块到 `/var/rc3_driver_backup`（141 个 ko + `version.info`）。
3. 将 b050 整套 `.ko` + `version.info` 拷入 `/var/davinci/driver`（脚本：`sparse_attention/ascendc310b/scripts/switch_310b_driver_b050.sh`）。
4. 重启。`/var/mini_upgraded` 已存在，固件升级流程会跳过，不会改动固件。

### 5.4 修复后验证（全部通过）

| 检查 | 结果 |
| --- | --- |
| 开机设备节点 | `/dev/davinci0` 开机即存在，属主 `HwHiAiUser` |
| `npu-smi info` | `310B / Health OK / 68°C / 8.9W / 显存 1151/11577 MB` |
| `acl.init` / `get_device_count` / `get_soc_name` | `0` / `1` / `Ascend310B1` |
| `set_device(0)` / `create_context` / `malloc` | 全部 `0`，指针有效 |
| H2D→D2H 往返（1024 fp32） | `match True` |
| 真实模型推理 | `mobilenetv3_100_bs1.om`：in 602112 B、out 8 B、`execute=0`、输出有限 |
| TS 固件 | `TS firmware load success`、`Tsdrv probe`、`platform drv init succeed` |
| `libopapi.so` PFA/IFA 符号 | 各 5 处 |

## 6. 硬件实测补充（npu-smi / 驱动侧）

| 项 | 实测值 | 来源 |
| --- | --- | --- |
| SoC | `Ascend310B1` | `acl.get_soc_name()` |
| AI Core | **1 个**，`ai_core_freq=1250 MHz`，`ai_core_bitmap=0x1` | `dmesg` PG info |
| AI CPU / 控制 CPU | 1 个（id=3）/ 3 个（bitmap=0x7） | `devdrv_devinfo_create` |
| 显存 | 11577 MB，时钟 2131 MHz，Hugepages 15/15 | `npu-smi info -t memory` |
| 板卡 | `board_id=33150`，Product `IT22MMDA`，SN `102366641614`，PCB A / BOM 1 | `npu-smi info -t board` |
| 功耗 / 温度 | 8.9 W（额定）/ 68 °C | `npu-smi info -t common` |
| 内核 | `5.10.0+`，2023-10-20 构建，4 CPU 上报（3 可用） | `dmesg` |

注意：**只有 1 个 AI Core**，是 310B 系列的最小配置。适合做功能/可移植性验证，不适合做性能对等结论。

## 7. 对迁移结论的影响

- 原判断"310B 可能没有 PFA/IFA、稠密基线要自写"→ **实测确认成立**：310B 上确实没有厂商 PFA/IFA，稠密基线必须自建（见第 8 节）。
- 设备本身已恢复（驱动修复），但 aclnn 单算子路径因 `opp` 运行时内核库缺失而不可用；图 om 路径可用（`mobilenetv3_100_bs1.om` 推理通过）。
- 单 AI Core（1250 MHz）意味着 310B 上的价值定位是**多平台可移植性证明**，而非吞吐对比；性能类结论仍需在 310P 上给。
- 内存 11577 MB 限制模型规模：Qwen2.5-1.5B（$g{=}6$、$d{=}128$）在 16K 下 KV 约 0.47 GB、权重约 3.1 GB，是可行工作点；7B 不可行。
- **无 `torch_npu`**：310B 上的实现路径只能是 ACL/aclnn（C++ 或 pyACL），不能直接复用 310P 的 PyTorch 侧流水线。这是迁移的主要工程量所在。

## 8. 关键否证：310B 无厂商注意力算子 + opp 内核库缺失（2026-11-26 实测）

### 8.1 两个独立的阻塞

| # | 阻塞 | 证据 |
| --- | --- | --- |
| 1 | CANN 7.0.RC1 未在 310B 注册 PFA/IFA/FlashAttentionScore | `config/ascend310b/aic-ascend310b-ops-info.json` 共 693 个算子，`PromptFlashAttention`/`IncreFlashAttention`/`FlashAttentionScore` 出现次数均为 0；对照 `ascend910b` 三个都有 |
| 2 | 板端 `opp` 运行时内核库缺失，任何 aclnn 单算子都无法执行 | 无 `opp/built-in/op_impl/ai_core/tbe/kernel/` 与 `opp/static_kernel/`；`ascend-toolkit/7.0.RC1/opp/built-in/Ascend-opp_rt-minios.aarch64.tar.gz` 用 `tar tzf` 报错（损坏）；实测 `aclnnAdd` 返回 `561000`，日志 `Cannot parse json for config file [.../kernel/config/ascend310b/add.json]` → `Op Add does not has any binary` |

### 8.2 实测记录

| 实验 | 结果 |
| --- | --- |
| `aclnnPromptFlashAttentionGetWorkspaceSize`（BSH/fp16/B1S256H8N8D64） | `361001`（ACLNN_ERR_PARAM_INVALID，参数校验阶段即拒绝） |
| `aclnnAdd`（fp16，4096 元素） | `561000`，日志指向 `add.json` 缺失 / 无 binary |
| ATC `--singleop` Add → `Ascend310B1` | **成功**，产出 `0_Add_...om` |
| ATC `--singleop` MatMul / SoftmaxV2 → `Ascend310B1` | **成功** |
| ATC `--singleop` PromptFlashAttention → `Ascend310B1` | 卡在 `inputLayout` 属性类型（`str`/`list_str` 均不被 single_op_parser 支持），310P 同样报错 → 该路径无法验证 PFA，属工具限制 |
| `aclmdlLoadFromFile` 加载 singleop om | `545002`（`ACL_ERROR_GE_EXEC_LOAD_MODEL_PARTITION_FAILED`），singleop om 不能走模型加载路径 |
| 图 om（`mobilenetv3_100_bs1.om` 等样例） | 板端存在多份，此前已验证 `aclmdlExecute` 成功 |

### 8.3 官方文档交叉验证（CANN 8.0 / 9.0 / 9.2）

| 算子 | Atlas 200I/500 A2（310B） |
| --- | --- |
| `aclnnPromptFlashAttentionV3` | 未列入支持型号（仅 Atlas A2 + Atlas 推理系列/310P） |
| `aclnnFusedInferAttentionScore` | 不支持 |
| `aclnnFlashAttentionVarLenScoreV5` | 不支持 |
| `aclnnSparseFlashAttention` | 不支持 |

即：**不是 7.0.RC1 版本旧的问题，310B 在产品定义上就没有融合注意力算子**（MindIE 在 310B 上走的是自研 kernel，不走 aclnn PFA）。

### 8.4 对"搭 310B PFA 基线"的结论

`aclnn PFA 最小基线` 在 310B 上**不可实现**，需要换路线：

1. **图 om 路线（可行，已验证工具链）**：把注意力表达成受支持算子组成的图（MatMul / SoftmaxV2 / Mul / ReduceSum / Gather），ATC 编成 om，`aclmdlExecute` 执行。可作为稠密基线 + 稀疏选块的载体。
2. **自写 Ascend C kernel（最贴合研究目标）**：310B 本来就没有稀疏注意力算子，自研 kernel 反而是唯一能体现方法差异的路径；仓库已有 Ascend C 自定义算子经验可复用。
3. **修 `opp` 内核库（必要前置）**：重装 `Ascend-cann-toolkit_7.0.RC1_linux-aarch64.run`，恢复 `kernel/` + `static_kernel/`。修好后 aclnn 单算子（MatMul/Softmax 等）可用，但 **PFA 仍然没有**。

## 9. 关键发现：本板必须用 `--soc_version=AS31XM1X` 编译（2026-11-26 实测）

### 9.1 现象

`aclmdlLoadFromFile` 加载**本板 ATC 自己编译**的 om 返回 `545002`，plog 逐层报错：

```
RUNTIME ModelCheckArchVersion: Start to check omArchVersion=2, archType=10
RUNTIME ModelCheckArchVersion failed, omArchVersion=2, archType=10
RUNTIME rtModelCheckCompatibility: supported socVerion=Ascend310B1, but the model socVerion=Ascend310B1
RUNTIME rtModelCheckCompatibility: ErrCode=507008, desc=[soc version error]
GE      LoadRootModel: 545002(Failed to load model partition.)
```

注意 SoC 名两边都是 `Ascend310B1`、完全一致；真正卡住的是 **arch 版本**：om 写的是 `2`，运行时要求 `10`。

### 9.2 根因

| 侧 | 值 | 来源 |
| --- | --- | --- |
| 编译器侧（7.0.RC1） | `Ascend310B1.ini` → `Arch_type=2` | `compiler/data/platform_config/Ascend310B1.ini` |
| 运行时/驱动侧（本板实际） | `archType=10` | `ModelCheckArchVersion` 日志 |
| 与 10 对应的 ini | **`AS31XM1X.ini` → `Arch_type=10`** | 同目录 |

即：**7.0.RC1 的 `Ascend310B1` 平台配置与这块板实际芯片不是同一 arch**。板上能正常加载的样例 om 也印证了这一点——它的内嵌编译命令是：

```
/usr/local/Ascend/ascend-toolkit/6.2.T101/aarch64-linux/bin/atc.bin ... --soc_version=Ascend310B1Z
```

用的是 **6.2.T101** 工具链 + `Ascend310B1Z`（7.0.RC1 已不接受该名字，报 `Soc version [Ascend310B1Z] is invalid`）。`310B1Z` 这个 Z 后缀变体对应的就是 `Arch_type=10`。

### 9.3 结论与操作约定

> **310B 板上的 ATC 编译一律加 `--soc_version=AS31XM1X`**，否则产出的 om 无法加载（`545002`）。
> 设备自报的 SoC 名仍是 `Ascend310B1`（`aclrtGetSocName`），不要被它误导去用 `Ascend310B1` 编译。

实测对照（同一张 `attn_dense.onnx`）：

| `--soc_version` | ATC | 加载 | 执行 |
| --- | --- | --- | --- |
| `Ascend310B1` | 成功 | `545002` arch 不匹配 | — |
| `Ascend310B1Z` | 失败（7.0.RC1 不认） | — | — |
| **`AS31XM1X`** | 成功 | **成功** | **成功，对拍 PASS** |
