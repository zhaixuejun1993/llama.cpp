# Qwen3-VL 视觉模型在 OpenVINO NPU 后端上的使能总结

> 中文版在前，[English version](#english-version) 在后。

**当前状态：** Qwen3-VL-4B 的语言模型和视觉编码器都能完整跑在 NPU 上，狗图回答正确："a yellow Labrador Retriever standing on a grassy field"。只把视觉编码器放 CPU（`--no-mmproj-offload`）也能正常工作。

**代码：** llama.cpp 提交 `f59c408a1 ggml-openvino: support qwen3-vl vision on NPU`，分支 `xuejun/lenovo-gemma4-support`，基于 `8256cf4a8`（Gemma4 视觉支持），已推送到 `zhaixuejun1993/llama.cpp`。改了 3 个文件，共 +14 / −6 行。

**模型：** `0-new-native-genai-files/models/unsloth-qwen3vl/`
- `Qwen3-VL-4B-Instruct-Q4_K_M.gguf`（2.4 GB）
- `mmproj-F16.gguf`（0.8 GB）

---

## 1. 背景：Qwen3-VL 和 Gemma4 vision 有什么不同

Gemma4 视觉已经能在 NPU 上运行（提交 `8256cf4a8`）。Qwen3-VL 复用同一套路径，但有两个结构差异。正好是这两个差异各暴露了一个缺口。

| | Gemma4 E2B | Qwen3-VL-4B | 对应缺口 |
|---|---|---|---|
| mmproj 输出宽度 | 1536（= LLM `n_embd`） | 10240 = 2560 ×（1 主 + 3 deepstack） | |
| LLM 中 `inp_embd` 后面接的第一个算子 | `MUL`（× `inp_scale_rows`） | `VIEW`（切出主 embedding 和 3 路 deepstack） | 缺口 1 |
| 视觉编码器的 2D RoPE | 两个独立输入 `pos_x`、`pos_y`，每个只有 1 个平面 | 一个输入 `positions`，4 个平面拼在一起（`GGML_ROPE_TYPE_VISION`） | 缺口 2 |
| 视觉编码器有无 KV cache | 无 | 无 | 缺口 2 |

### 数据流

```mermaid
flowchart LR
  IMG["图像"] --> PRE["CPU 预处理<br/>patch 16x16"]
  PRE --> ENC["视觉编码器 24 层<br/>n_embd 1024, 16 heads<br/>2D vision RoPE (positions: 4 个平面)"]
  ENC --> MRG["2x2 patch merge + 投影<br/>+ deepstack 3 层特征"]
  MRG --> EMB["inp_embd [10240, n_tok]"]
  EMB --> V0["VIEW 0..2559<br/>第 0 层输入"]
  EMB --> V1["VIEW 2560..10239<br/>deepstack: 加到第 0/1/2 层输出"]
  V0 --> LLM["Qwen3-VL LLM 36 层<br/>IMROPE (inp_pos: 4 个平面)"]
  V1 --> LLM
```

狗图：1584 个 patch，2×2 合并后是 396 个图像 token。加上文本，整个 prompt 共 412 个 token。

---

## 2. 初始测试：问题在哪里

| 配置 | 结果 |
|---|---|
| 全 CPU（`-dev none --no-mmproj-offload`） | 正确："yellow Labrador Retriever…" |
| LLM 在 NPU、编码器在 CPU，纯文本 | 正确："The capital of France is Paris." |
| LLM 在 NPU、编码器在 CPU，狗图 | **失败**：`failed to process mtmd chunk` |
| 全 NPU，狗图 | **失败**，报错相同 |

报错：
```
static graph kind=prefill, input_tokens=396, chunk_size=512
ov::Exception: Reshape (Kcur-0 f32[1,396,8,128]) -> Requested output shape [1,1,1,1024] is incompatible
failed to decode image
```

编码器放在 CPU 上也失败，说明第一个问题在 LLM 一侧，即缺口 1。修掉缺口 1 后，全 NPU 不再报错，但回答变成 "**four identical** yellow Labradors…"，于是暴露出编码器一侧的缺口 2。

---

## 3. 缺口 1：LLM 静态图不认识 Qwen3-VL 的图像 embedding 输入

### 3.1 现象

NPU 跑的是静态图，每个输入的 token 维度必须固定。规则在 [ggml-decoder.cpp](../ggml-decoder.cpp#L1509) 的 `get_graph_input_shape`：
- `inp_tokens`、`inp_pos`、mask 等固定为 chunk 大小（prefill 为 512，decode 为 1）。
- Gemma4 的图像输入是 `inp_embd * inp_scale_rows`，命中 `is_inp_embd_rows()`，形状被固定为 `[1, 1, chunk, n_embd]`。
- Qwen3-VL 的 `inp_embd` 后面接的是 `VIEW`，**没有任何规则命中**，形状按本次调用的实际值取 `[1, 1, 396, 10240]`。

结果同一张图里，`inp_embd` 是 396 行，`inp_pos`、mask 等其他输入却是 512 行。后续 attention 里的 Reshape 对不上，于是报错。

### 3.2 原因

1. [ggml-decoder.h](../ggml-decoder.h#L561) 里的 `is_inp_embd_rows()` 只认 `MUL` 这种消费者，即 Gemma 的写法。
2. 计算图输入经过 VIEW 解析后，传给 `get_graph_input_shape` 的 `op` 是 VIEW 的**下游**算子，不是 `inp_embd` 直接的使用者。所以就算放宽第 1 条的判断，这里传进去的 `op` 也不对。

### 3.3 修复

| 文件 | 改动 |
|---|---|
| [ggml-decoder.h](../ggml-decoder.h#L561) | `is_inp_embd_rows()` 增加一种情况：名为 `inp_embd` 的 F32 图输入，后面接 `VIEW`，也算 embd rows。原来 `MUL` 分支的判断条件不变，Gemma 不受影响 |
| [ggml-decoder.cpp](../ggml-decoder.cpp#L1509) | 判断时同时用 `get_tensor_used_op(input)`（`inp_embd` 真正的使用者）再试一次 |

命中后，静态形状固定为 `[1, 1, chunk, 10240]`（prefill）或 `[1, 1, 1, 10240]`（decode）。`utils.cpp` 里已有的 `is_inp_embd_rows` 分支直接复用，没有改：prefill 按 chunk 补零，decode 取单行。

### 3.4 验证

LLM 在 NPU、编码器在 CPU，狗图回答 "yellow Labrador Retriever"，和全 CPU 一致。原来 396 个图像 token 的 Reshape 报错消失，它们在一个 512 的 chunk 里正常跑完。

---

## 4. 缺口 2：视觉编码器的位置输入在 NPU 上错位

### 4.1 现象

全 NPU 时回答变成 "four identical yellow Labradors…"。因为 LLM 一侧已经验证过没问题，所以错在视觉编码器算出的图像 embedding。

### 4.2 定位过程

**第 1 步：比较最终 embedding。** 用合成彩虹图（256×256，即 16×16 个 patch，合并后 64 个 token）分别在 CPU 和 NPU 上跑编码器，比较 64 × 10240 的输出：

| | 余弦相似度均值 |
|---|---|
| 全部 | 0.806（最低 0.36） |
| 主 embedding | 0.82 |
| deepstack 1 / 2 / 3 | 0.95 / 0.81 / 0.83 |

把每个 NPU token 和 CPU 的全部 token 比较，最相似的基本都是同一位置。所以 token 没有被重排，问题不在 2×2 merge 的 permute/reshape 上。

**第 2 步：逐节点比较第 0 层。**

| 节点 | 余弦相似度 | 结论 |
|---|---|---|
| `ln1-0` | 1.000 | 一致 |
| `node_35`（QKV 矩阵乘 + bias） | 1.000 | 一致 |
| `Qcur_rope-0` | **0.916** | **第一个不一致的算子** |
| `Kcur_rope-0` | **0.919** | 同上 |
| `node_46` / `kqv_out-0`（flash attention 输出） | 0.950 | 被 RoPE 的误差带偏 |

另外两点排除：
- V 路径完全一致。
- 把 flash attention 换成手动 matmul + softmax，结果完全一样，所以 flash attention 不是原因。

**第 3 步：从 RoPE 输出反推每个 token 的旋转角。** 角度对应的位置值如下（第 0 维用平面 0，第 16 维用平面 1）：

| token | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| CPU 平面 0（y） | 0 | 0 | 1 | 1 | 0 | 0 | 1 | 1 |
| NPU 平面 0（y） | 0 | 0 | 1 | 1 | 0 | 0 | 1 | 1 |
| CPU 平面 1（x） | 0 | 1 | 0 | 1 | 2 | 3 | 2 | 3 |
| NPU 平面 1（x） | **1.79** | 0 | 0 | 1 | 1 | 0 | 0 | 1 |

平面 0 完全正确。NPU 的平面 1 实际上是"**平面 0 右移一位，第 0 个 token 是垃圾值**"。由此可以确定：送进 NPU 的位置平面错位了。

### 4.3 原因

`positions` 是 I32 张量，长度 4 × n_pos，4 个平面依次拼接。static prefill 把它拆成按平面补齐的输入，代码在 [utils.cpp](../utils.cpp#L976) 的 `get_ov_input_tensor_static_prefill`：

```cpp
const size_t input_len = ggml_decoder->get_input_len();   // 来自 compute_llm_params
...
src = data + (p * input_len + chunk_index * chunk_size) * element_size;   // 第 p 个平面的起点
```

- `input_len` 是 `compute_llm_params` 从 **KV cache 的 attention** 推出来的。LLM 图里它等于本次的 token 数，所以以前 Qwen3-VL LLM 的 IMROPE 一直正常。
- 视觉编码器**没有 KV cache**，`input_len` 保持默认值 −1。赋给 `size_t` 后变成 `SIZE_MAX`。
- `p * SIZE_MAX` 按 2^64 取模，等于 −p。所以第 p 个平面实际从 `data[i − p]` 开始读：
  - 平面 1 的 token 0 读到 `data[−1]`，越界，得到垃圾值 1.79。
  - 平面 1 的 token i ≥ 1 读到 `data[i − 1]`，也就是平面 0 右移一位。
- `chunk_valid_size = min(chunk_size, input_len − …)` 因为 `input_len` 是 `SIZE_MAX`，结果仍等于 chunk_size。所以只有平面偏移出错，长度没错，也就不会报错，只是悄悄算错。
- VISION RoPE 的 `n_dims = 32`，只用到平面 0（y）和平面 1（x）。所以实际受影响的是 x 坐标。x 方向位置全错，横向的空间关系就乱了，这和"四只一样的狗排成一行"的症状吻合（这是推测）。

### 4.4 修复

[utils.cpp](../utils.cpp#L981)：平面长度改为直接从张量本身算，不再依赖 `input_len`。

```cpp
const size_t plane_len = ggml_tensor->ne[0] / n_planes;
src = data + (p * plane_len + chunk_index * chunk_size) * element_size;
```

- **LLM 图：** `ne[0] / 4` 本来就等于 `input_len`，行为不变。
- **视觉编码器：** 平面长度正确，等于 n_pos。
- **Gemma4 视觉：** `pos_x`、`pos_y` 各只有 1 个平面，不进入这个分支，不受影响。

### 4.5 验证

彩虹图编码器输出，CPU 与 NPU 对比：

| | 修复前 | 修复后 |
|---|---|---|
| 余弦相似度均值 | 0.806 | **0.9997** |
| 最低 | 0.359 | 0.994 |
| 主 / deepstack 1 / 2 / 3 | 0.82 / 0.95 / 0.81 / 0.83 | 0.9997 / 0.9999 / 0.9998 / 0.9995 |

全 NPU 狗图回答恢复为 "a **yellow Labrador Retriever** standing on a grassy field"。

---

## 5. 最终测试结果（狗图，首次请求）

测试条件：每种配置冷启动一次服务器，只发一个请求，`temperature = 0`，`max_tokens = 128`。LLM 侧的 NPU 环境变量都相同：

```
GGML_OPENVINO_DEVICE=NPU
GGML_OPENVINO_PREFILL_CHUNK_SIZE=512
GGML_OPENVINO_NPU_HOST_GATHER=1
GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT=q8_0_c
GGML_OPENVINO_LAZY_HOST_THRESHOLD_MB=128
GGML_OPENVINO_REDUCE_COMPILE_MEM=1
GGML_OPENVINO_KV_ONLY_PREFILL=1
```

参数：`-c 4096 -np 1 -b 3072 -ub 1024 -fa 1 --ctx-checkpoints 0 --cache-ram 0 --reasoning off`。

| 配置 | 回答 | prompt（412 token） | 生成速度 | 峰值内存 |
|---|---|---|---|---|
| 全 CPU（参考） | yellow Labrador Retriever | 15.2 s | 15.5 t/s | 5.8 GB |
| LLM 在 NPU + 编码器在 CPU | yellow Labrador Retriever | 130 s | 18.6 t/s | 7.67 GB |
| **全 NPU** | **yellow Labrador Retriever** | 315 s | 18.6 t/s | 9.52 GB |

- 两种 NPU 配置生成速度相同，因为解码都在 NPU 上。
- 全 NPU 的首次请求多出约 180 秒、内存多约 1.9 GB。我推测主要是首次编译 NPU 编码器的开销，但没有单独拆分计时。
- 两种 NPU 配置的 prompt 时间都远高于 CPU。原始推理每个 chunk 约 0.6 s，所以我推测大部分时间花在首次编译上，没有验证。

### 设备分配核实（`-lv 4` + `GGML_SCHED_DEBUG=1`）

| 组件 | 全 NPU | 编码器在 CPU |
|---|---|---|
| LLM 设备 | `OPENVINO2 (NPU 5010)`，`offloaded 37/37 layers` | 同左 |
| LLM 计算图 | `nodes = 1278, splits = 1` | 同左 |
| 编码器后端 | `mtmd_backends: using OPENVINO backend` | `mtmd_backends: using CPU backend` |
| 编码器计算图 | `graph splits = 1, nodes = 766`，无 "unsupported operators" 警告 | `graph splits = 1` |
| OpenVINO 内部 | 搜不到 `naive` / `fallback` / `HETERO` | — |

全 NPU 时日志里还有两处 CPU 字样，都属于设计如此，不是回退：
- `CPU_Mapped model buffer 304 MiB`：放在主机内存的 token embedding 权重（配合 `NPU_HOST_GATHER`），属于 NPU 那一段计算图。
- `mtmd CPU compute buffer 24.93 MiB`：ggml 调度器的输入暂存区，没有计算节点在 CPU 上运行。

### Gemma4 视觉回归

用最新构建、相同环境变量全 NPU 跑狗图：回答 "a **Golden Retriever**"，与之前一致。prompt 197 token 用 117 s，生成 23.3 t/s，峰值内存 10.63 GB。

---

## 6. 调试方法与工具

这次定位用到的方法，以后排查其他视觉编码器时可以直接复用：

1. **缩小输入。** 用 `llama-mtmd-debug -p encode` 只跑编码器，配合合成彩虹图（256×256），不用启动 server。
2. **先比最终输出，再逐节点比。** 先用最终 embedding 的逐 token 余弦相似度，判断是数值错误还是 token 重排；再在 CPU 和 NPU 上把指定中间节点 dump 出来逐个比较，找到第一个不一致的算子。
3. **分析该算子的数学性质。** RoPE 输出可以反推出每个 token 的旋转角，直接看出位置输入错在哪里。

| 工具 | 用途 |
|---|---|
| `qwen3vl_encdbg.ps1`（工作区脚本） | 跑编码器，参数有 `-Npu`、`-Size`、`-Image`、`-DebugNodes`。NPU 侧通过 `GGML_OPENVINO_DEBUG_NODE` dump 中间节点 |
| `encdbg_emb.py` | 最终 embedding 的逐 token / 逐段余弦相似度，并检测 token 重排 |
| `encdump_cmp.py` | 逐节点比较 CPU 和 NPU 的 dump |
| `encdump_angle.py` | 从 RoPE 输出反推每个 token 的位置 |
| `qwen3vl_test.ps1`（工作区脚本） | 端到端 server 狗图测试，参数有 `-CpuEncoder`、`-TextOnly`、`-Model`、`-Mmproj`、`-ExtraArgs` |

调试期间对 mtmd-debug.cpp、utils.cpp（tensor dump）和 flash_attn_ext.cpp（手动 attention 开关）的临时改动都已还原，没有进入提交。

**注意：** 开着逐节点回调时，NPU 在第一个 `IM2COL → RESHAPE → MUL_MAT` 节点就报错 `Model references undeclared parameters`。这是逐节点 naive 模式自身的问题，所以 NPU 侧改为整图运行，再用 `GGML_OPENVINO_DEBUG_NODE` 把中间节点作为额外输出取出来。

---

## 7. 使用方法

工作区 `.vscode/launch.json` 里有配置 "llama-server Qwen3-VL 4B vision (OpenVINO NPU, no cache)"。启动后打开 http://127.0.0.1:8080 ，在网页里附上图片即可。

- 全 NPU：直接用这个配置。
- 编码器放 CPU（首次请求更快、内存更少）：在 args 里加 `--no-mmproj-offload`。

---

## 8. 遗留问题与后续

1. **首次请求慢。** 全 NPU 的 prompt 阶段 315 s，编码器放 CPU 时 130 s。这两个配置都没开编译缓存和 blob 预构建，需要拆分计时，看编译和推理各占多少。
2. **稳态性能没测。** 编码器第二次运行不再编译，需要对同一个 server 连续发两次请求，才能比较全 NPU 和编码器放 CPU 的真实编码速度。
3. **编译缓存。** 视觉编码器没有 KV cache，走 `no_kv_cache` 路径（编译时不用 NPUW）。它能否用 `COMPILED_MODEL_CACHE_DIR` 和 weightless bank 还没验证。
4. **其他输入尺寸。** 只测了狗图（1584 个 patch）和彩虹图（256 个 patch）。图像尺寸一变，编码器图形状就变，每个新尺寸都会重新编译一次。
5. **调试文件清理。** 工作区根目录的 `encdbg_*`、`encdump/`、`qwen3vl_npu*`、`qwen3vl_cpuenc*` 等文件不在提交里，需要时可删除。
6. **上游。** 提交 `f59c408a1` 已推送到 `zhaixuejun1993/llama.cpp` 的 `xuejun/lenovo-gemma4-support`，还没有提 PR。

---
---

<a id="english-version"></a>

# English version: enabling Qwen3-VL vision on the OpenVINO NPU backend

**Status:** the Qwen3-VL-4B language model and vision encoder both run fully on the NPU, and the dog image is answered correctly: "a yellow Labrador Retriever standing on a grassy field". Keeping only the vision encoder on the CPU (`--no-mmproj-offload`) also works.

**Code:** llama.cpp commit `f59c408a1 ggml-openvino: support qwen3-vl vision on NPU`, branch `xuejun/lenovo-gemma4-support`, on top of `8256cf4a8` (Gemma4 vision support), pushed to `zhaixuejun1993/llama.cpp`. 3 files changed, +14 / −6 lines.

**Models:** `0-new-native-genai-files/models/unsloth-qwen3vl/`
- `Qwen3-VL-4B-Instruct-Q4_K_M.gguf` (2.4 GB)
- `mmproj-F16.gguf` (0.8 GB)

---

## 1. Background: how Qwen3-VL differs from Gemma4 vision

Gemma4 vision already ran on the NPU (commit `8256cf4a8`). Qwen3-VL reuses the same path but differs structurally in two ways, and each difference exposed one gap.

| | Gemma4 E2B | Qwen3-VL-4B | Gap |
|---|---|---|---|
| mmproj output width | 1536 (= LLM `n_embd`) | 10240 = 2560 × (1 main + 3 deepstack) | |
| First op consuming `inp_embd` in the LLM | `MUL` (× `inp_scale_rows`) | `VIEW` (slices out the main embedding and 3 deepstack parts) | Gap 1 |
| Vision encoder 2D RoPE | Two separate inputs `pos_x`, `pos_y`, one plane each | One input `positions` with 4 planes concatenated (`GGML_ROPE_TYPE_VISION`) | Gap 2 |
| Vision encoder KV cache | None | None | Gap 2 |

### Data flow

```mermaid
flowchart LR
  IMG["image"] --> PRE["CPU preprocessing<br/>16x16 patches"]
  PRE --> ENC["vision encoder, 24 layers<br/>n_embd 1024, 16 heads<br/>2D vision RoPE (positions: 4 planes)"]
  ENC --> MRG["2x2 patch merge + projection<br/>+ 3 deepstack layer features"]
  MRG --> EMB["inp_embd [10240, n_tok]"]
  EMB --> V0["VIEW 0..2559<br/>layer 0 input"]
  EMB --> V1["VIEW 2560..10239<br/>deepstack: added to outputs of layers 0/1/2"]
  V0 --> LLM["Qwen3-VL LLM, 36 layers<br/>IMROPE (inp_pos: 4 planes)"]
  V1 --> LLM
```

Dog image: 1584 patches, merged 2×2 into 396 image tokens. With the text, the whole prompt is 412 tokens.

---

## 2. Initial test: where it failed

| Configuration | Result |
|---|---|
| All CPU (`-dev none --no-mmproj-offload`) | Correct: "yellow Labrador Retriever…" |
| LLM on NPU, encoder on CPU, text only | Correct: "The capital of France is Paris." |
| LLM on NPU, encoder on CPU, dog image | **Failed**: `failed to process mtmd chunk` |
| All NPU, dog image | **Failed**, same error |

Error:
```
static graph kind=prefill, input_tokens=396, chunk_size=512
ov::Exception: Reshape (Kcur-0 f32[1,396,8,128]) -> Requested output shape [1,1,1,1024] is incompatible
failed to decode image
```

It also failed with the encoder on the CPU, so the first problem was on the LLM side (Gap 1). After fixing Gap 1, the all-NPU run no longer errored, but answered "**four identical** yellow Labradors…", which exposed Gap 2 on the encoder side.

---

## 3. Gap 1: the LLM static graph did not recognise Qwen3-VL's image embedding input

### 3.1 Symptom

The NPU runs static graphs, so every input's token dimension must be fixed. The rules are in `get_graph_input_shape` in [ggml-decoder.cpp](../ggml-decoder.cpp#L1509):
- `inp_tokens`, `inp_pos`, the mask and similar inputs are fixed to the chunk size (512 for prefill, 1 for decode).
- Gemma4's image input is `inp_embd * inp_scale_rows`, which matches `is_inp_embd_rows()`, so its shape is fixed to `[1, 1, chunk, n_embd]`.
- Qwen3-VL's `inp_embd` is consumed by a `VIEW`. **No rule matched**, so its shape came from the actual call: `[1, 1, 396, 10240]`.

Within the same graph, `inp_embd` had 396 rows while `inp_pos`, the mask and the other inputs had 512. The Reshape in attention then failed.

### 3.2 Cause

1. `is_inp_embd_rows()` in [ggml-decoder.h](../ggml-decoder.h#L561) only accepted a `MUL` consumer (Gemma's pattern).
2. After graph inputs are resolved through VIEWs, the `op` passed to `get_graph_input_shape` is the op **downstream** of the VIEW, not the direct user of `inp_embd`. So relaxing check 1 alone would still be given the wrong `op`.

### 3.3 Fix

| File | Change |
|---|---|
| [ggml-decoder.h](../ggml-decoder.h#L561) | `is_inp_embd_rows()` also accepts an F32 graph input named `inp_embd` that is consumed by a `VIEW`. The existing `MUL` condition is unchanged, so Gemma is unaffected |
| [ggml-decoder.cpp](../ggml-decoder.cpp#L1509) | Also retries the check with `get_tensor_used_op(input)`, the real user of `inp_embd` |

When it matches, the static shape is fixed to `[1, 1, chunk, 10240]` (prefill) or `[1, 1, 1, 10240]` (decode). The existing `is_inp_embd_rows` branch in `utils.cpp` is reused unchanged: prefill pads to the chunk with zeros, decode takes a single row.

### 3.4 Validation

With the LLM on the NPU and the encoder on the CPU, the dog image is answered "yellow Labrador Retriever", the same as all-CPU. The 396-token Reshape error is gone; the image tokens run in a single 512 chunk.

---

## 4. Gap 2: vision encoder position input misaligned on the NPU

### 4.1 Symptom

All-NPU answered "four identical yellow Labradors…". The LLM side had already been verified, so the error was in the image embeddings produced by the vision encoder.

### 4.2 How it was located

**Step 1: compare final embeddings.** A synthetic rainbow image (256×256, i.e. 16×16 patches, 64 tokens after merging) was encoded on CPU and on NPU, and the 64 × 10240 outputs were compared:

| | Mean cosine similarity |
|---|---|
| All | 0.806 (min 0.36) |
| Main embedding | 0.82 |
| deepstack 1 / 2 / 3 | 0.95 / 0.81 / 0.83 |

Comparing each NPU token against all CPU tokens, the best match was almost always the same position. So tokens were not permuted, and the 2×2 merge permute/reshape was not the problem.

**Step 2: compare layer 0 node by node.**

| Node | Cosine similarity | Conclusion |
|---|---|---|
| `ln1-0` | 1.000 | Matches |
| `node_35` (QKV matmul + bias) | 1.000 | Matches |
| `Qcur_rope-0` | **0.916** | **First mismatching op** |
| `Kcur_rope-0` | **0.919** | Same |
| `node_46` / `kqv_out-0` (flash attention output) | 0.950 | Carries the RoPE error forward |

Two more things were ruled out:
- The V path matched exactly.
- Replacing flash attention with a manual matmul + softmax gave identical output, so flash attention was not the cause.

**Step 3: recover each token's rotation angle from the RoPE output.** Position values implied by the angles (dim 0 uses plane 0, dim 16 uses plane 1):

| token | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| CPU plane 0 (y) | 0 | 0 | 1 | 1 | 0 | 0 | 1 | 1 |
| NPU plane 0 (y) | 0 | 0 | 1 | 1 | 0 | 0 | 1 | 1 |
| CPU plane 1 (x) | 0 | 1 | 0 | 1 | 2 | 3 | 2 | 3 |
| NPU plane 1 (x) | **1.79** | 0 | 0 | 1 | 1 | 0 | 0 | 1 |

Plane 0 is fully correct. NPU plane 1 is actually "**plane 0 shifted right by one, with garbage at token 0**". This shows the position planes fed to the NPU were misaligned.

### 4.3 Root cause

`positions` is an I32 tensor of length 4 × n_pos, with the 4 planes concatenated. Static prefill splits it into per-plane padded inputs in `get_ov_input_tensor_static_prefill` in [utils.cpp](../utils.cpp#L976):

```cpp
const size_t input_len = ggml_decoder->get_input_len();   // from compute_llm_params
...
src = data + (p * input_len + chunk_index * chunk_size) * element_size;   // start of plane p
```

- `input_len` is derived by `compute_llm_params` from **KV-cache attention**. In LLM graphs it equals the token count of the call, which is why the Qwen3-VL LLM's IMROPE always worked.
- The vision encoder has **no KV cache**, so `input_len` keeps its default of −1. Assigned to `size_t` it becomes `SIZE_MAX`.
- `p * SIZE_MAX` modulo 2^64 equals −p, so plane p actually starts reading at `data[i − p]`:
  - Plane 1, token 0 reads `data[−1]`, out of bounds, giving the garbage value 1.79.
  - Plane 1, token i ≥ 1 reads `data[i − 1]`, i.e. plane 0 shifted right by one.
- `chunk_valid_size = min(chunk_size, input_len − …)` still equals chunk_size because `input_len` is `SIZE_MAX`. So only the plane offset was wrong, not the length. Nothing errored; the result was just silently wrong.
- VISION RoPE has `n_dims = 32` and only uses plane 0 (y) and plane 1 (x), so the x coordinate is what was affected. With all x positions wrong, horizontal spatial relationships are scrambled, which fits the "four identical dogs in a row" symptom (this is an inference).

### 4.4 Fix

[utils.cpp](../utils.cpp#L981): compute the plane length from the tensor itself instead of relying on `input_len`.

```cpp
const size_t plane_len = ggml_tensor->ne[0] / n_planes;
src = data + (p * plane_len + chunk_index * chunk_size) * element_size;
```

- **LLM graphs:** `ne[0] / 4` already equals `input_len`, so behaviour is unchanged.
- **Vision encoder:** the plane length is now correct (n_pos).
- **Gemma4 vision:** `pos_x` and `pos_y` have one plane each and never enter this branch, so it is unaffected.

### 4.5 Validation

Rainbow-image encoder output, CPU vs NPU:

| | Before | After |
|---|---|---|
| Mean cosine similarity | 0.806 | **0.9997** |
| Min | 0.359 | 0.994 |
| Main / deepstack 1 / 2 / 3 | 0.82 / 0.95 / 0.81 / 0.83 | 0.9997 / 0.9999 / 0.9998 / 0.9995 |

The all-NPU dog answer is back to "a **yellow Labrador Retriever** standing on a grassy field".

---

## 5. Final results (dog image, first request)

Conditions: one cold server start per configuration, a single request, `temperature = 0`, `max_tokens = 128`. All NPU configurations use the same LLM environment variables:

```
GGML_OPENVINO_DEVICE=NPU
GGML_OPENVINO_PREFILL_CHUNK_SIZE=512
GGML_OPENVINO_NPU_HOST_GATHER=1
GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT=q8_0_c
GGML_OPENVINO_LAZY_HOST_THRESHOLD_MB=128
GGML_OPENVINO_REDUCE_COMPILE_MEM=1
GGML_OPENVINO_KV_ONLY_PREFILL=1
```

Arguments: `-c 4096 -np 1 -b 3072 -ub 1024 -fa 1 --ctx-checkpoints 0 --cache-ram 0 --reasoning off`.

| Configuration | Answer | Prompt (412 tokens) | Decode | Peak memory |
|---|---|---|---|---|
| All CPU (reference) | yellow Labrador Retriever | 15.2 s | 15.5 t/s | 5.8 GB |
| LLM on NPU + encoder on CPU | yellow Labrador Retriever | 130 s | 18.6 t/s | 7.67 GB |
| **All NPU** | **yellow Labrador Retriever** | 315 s | 18.6 t/s | 9.52 GB |

- Both NPU configurations decode at the same speed because decode runs on the NPU in both.
- All-NPU's first request takes about 180 s longer and about 1.9 GB more memory. I believe this is mostly first-time compilation of the NPU encoder, but I did not time it separately.
- Both NPU configurations have much longer prompt times than CPU. Raw inference is about 0.6 s per chunk, so I believe most of the time is first-time compilation; this is not verified.

### Device placement check (`-lv 4` + `GGML_SCHED_DEBUG=1`)

| Component | All NPU | Encoder on CPU |
|---|---|---|
| LLM device | `OPENVINO2 (NPU 5010)`, `offloaded 37/37 layers` | Same |
| LLM graph | `nodes = 1278, splits = 1` | Same |
| Encoder backend | `mtmd_backends: using OPENVINO backend` | `mtmd_backends: using CPU backend` |
| Encoder graph | `graph splits = 1, nodes = 766`, no "unsupported operators" warning | `graph splits = 1` |
| Inside OpenVINO | No `naive` / `fallback` / `HETERO` found | — |

Two CPU mentions remain in the all-NPU log. Both are by design, not fallbacks:
- `CPU_Mapped model buffer 304 MiB`: the token embedding weights kept in host memory (for `NPU_HOST_GATHER`), part of the NPU graph.
- `mtmd CPU compute buffer 24.93 MiB`: the ggml scheduler's input staging buffer; no compute nodes run on the CPU.

### Gemma4 vision regression

With the latest build and the same environment variables, all-NPU on the dog image answers "a **Golden Retriever**", as before. 197 prompt tokens in 117 s, decode 23.3 t/s, peak memory 10.63 GB.

---

## 6. Debugging method and tools

These methods can be reused directly when debugging other vision encoders:

1. **Shrink the input.** Use `llama-mtmd-debug -p encode` to run only the encoder on a synthetic rainbow image (256×256), without starting the server.
2. **Compare the final output first, then node by node.** Per-token cosine similarity of the final embeddings tells numerical error apart from token permutation. Then dump selected intermediate nodes on CPU and NPU and compare them to find the first mismatching op.
3. **Use the op's math.** Each token's rotation angle can be recovered from the RoPE output, which shows directly what is wrong with the position input.

| Tool | Purpose |
|---|---|
| `qwen3vl_encdbg.ps1` (workspace script) | Runs the encoder; parameters `-Npu`, `-Size`, `-Image`, `-DebugNodes`. On NPU, intermediate nodes are dumped via `GGML_OPENVINO_DEBUG_NODE` |
| `encdbg_emb.py` | Per-token / per-segment cosine similarity of the final embeddings, plus permutation detection |
| `encdump_cmp.py` | Node-by-node comparison of CPU and NPU dumps |
| `encdump_angle.py` | Recovers each token's position from the RoPE output |
| `qwen3vl_test.ps1` (workspace script) | End-to-end server dog-image test; parameters `-CpuEncoder`, `-TextOnly`, `-Model`, `-Mmproj`, `-ExtraArgs` |

Temporary debug changes to mtmd-debug.cpp, utils.cpp (tensor dump) and flash_attn_ext.cpp (manual attention switch) were all reverted and are not in the commit.

**Note:** with the per-node callback enabled, the NPU fails at the first `IM2COL → RESHAPE → MUL_MAT` node with `Model references undeclared parameters`. This is a problem of the per-node naive mode itself, so the NPU side runs the whole graph instead and uses `GGML_OPENVINO_DEBUG_NODE` to expose intermediate nodes as extra outputs.

---

## 7. How to run

The workspace `.vscode/launch.json` has the configuration "llama-server Qwen3-VL 4B vision (OpenVINO NPU, no cache)". After it starts, open http://127.0.0.1:8080 and attach an image in the web UI.

- All NPU: use the configuration as is.
- Encoder on CPU (faster first request, less memory): add `--no-mmproj-offload` to args.

---

## 8. Open issues and next steps

1. **Slow first request.** The prompt phase takes 315 s all-NPU and 130 s with the encoder on CPU. Neither configuration uses a compile cache or a prebuilt blob; the timing needs to be split into compile and inference.
2. **Steady-state performance not measured.** The encoder does not recompile on its second run. Two consecutive requests to the same server are needed to compare the real encode speed of all-NPU vs encoder on CPU.
3. **Compile cache.** The vision encoder has no KV cache and takes the `no_kv_cache` path (compiled without NPUW). Whether it can use `COMPILED_MODEL_CACHE_DIR` and the weightless bank is not verified.
4. **Other input sizes.** Only the dog image (1584 patches) and the rainbow image (256 patches) were tested. A different image size changes the encoder graph shape, so each new size triggers a recompile.
5. **Debug file cleanup.** Files in the workspace root such as `encdbg_*`, `encdump/`, `qwen3vl_npu*` and `qwen3vl_cpuenc*` are not in the commit and can be deleted when no longer needed.
6. **Upstream.** Commit `f59c408a1` is pushed to `xuejun/lenovo-gemma4-support` on `zhaixuejun1993/llama.cpp`; no PR yet.
