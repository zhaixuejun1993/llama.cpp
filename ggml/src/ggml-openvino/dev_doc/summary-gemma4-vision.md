# Gemma 4 视觉模型在 OpenVINO NPU 后端上的使能总结

> 中文版在前，[English version](#english-version) 在后。逐步形状推导、`inp_scale_rows` / `token0` 的含义等更细的内容见工作区笔记 `.vscode/summary-vision-model.md`（未收入仓库）。

**当前状态：** gemma-4-E2B 的 LLM 和视觉编码器（含池化、投影层）都能完整跑在 NPU 上，狗图回答 "a **Golden Retriever**"。只把编码器放 CPU（`--no-mmproj-offload`）也能正常工作。

**代码：** llama.cpp 提交 `8256cf4a8 ggml-openvino: support gemma-4 vision encoder on NPU`，分支 `xuejun/lenovo-gemma4-support`，基于 `0fd5b456b`（Q3_K 支持）。9 个文件，+162 / −21，全部在 `ggml/src/ggml-openvino/` 下。之后的 `f59c408a1`（Qwen3-VL）在此基础上做了扩展，见 [summary-qwen3vl-vision.md](summary-qwen3vl-vision.md)。两个提交都已推送到 `zhaixuejun1993/llama.cpp`。

**模型：** `gemma-4-E2B` LLM（Q4_0）+ `mmproj-F16.gguf`（视觉编码器 + 投影层）。

---

## 1. 背景：视觉模型怎么接进 LLM

```mermaid
flowchart LR
  IMG["dog.jpg 700×577<br/>缩放到 720×576"] --> ENC["视觉编码器 16 层<br/>45×36 = 1620 个 patch<br/>2D RoPE (pos_x / pos_y)<br/>无 mask 注意力，无 KV cache"]
  ENC --> POOL["3×3 平均池化<br/>15×12 = 180 token"] --> PROJ["投影层 768 → 1536"]
  PROJ --> EMB["embd batch：inp_embd × inp_scale_rows<br/>+ token0（per-layer embedding 用）"] --> LLM["Gemma 4 LLM 35 层<br/>NPU 静态路径"]
```

一次看图请求在 NPU 上依次执行这些图：

| 顺序 | 图 | 特点 |
|---|---|---|
| 1 | LLM：开头 5 个文本 token | 普通静态 prefill |
| 2 | 视觉编码器 + 池化 + 投影层（一张 mmproj 图） | **没有 KV cache**，token 之间会混合（池化），不能切 chunk |
| 3 | LLM：180 行图像 embedding | **embd batch**：没有 token id，输入是 embedding 行 |
| 4 | LLM：结尾 12 个文本 token，然后 decode | 普通静态 prefill / decode |

第 2、3 步是原后端从来没遇到过的图，所有缺口都出在这两步。

---

## 2. 缺口总览

原 OpenVINO 后端的 NPU 静态路径是围绕 LLM 文本图设计的。按启用过程中依次遇到的顺序：

| # | 缺口 | 现象 | 修复 | 影响的图 |
|---|---|---|---|---|
| 1 | 静态路径假设每个图都有 KV cache 和 `inp_pos` | 编码器 / 投影层图跑不起来 | 识别 `no_kv_cache` 图：一次推理全部 token，不用 NPUW、不写模型缓存，允许没有位置输入 | 编码器、投影层 |
| 2 | embd batch 的输入没有静态形状规则 | 图像 embedding 进 LLM 时形状不对 | 新增 `is_inp_embd_rows`、`is_inp_tok_broadcast` | LLM 图像段 |
| 3 | naive 路径写回有 bug | 编码器输出错误（pooled 求和 −180582，参考 −697228） | 跳过 PERMUTE/TRANSPOSE 写回，按图中顺序写回 | 当时走 naive 的小图 |
| 4 | 2D RoPE 两个位置输入同名 | 同上 | 多个位置输入时保留各自的名字 | 编码器 |
| 5 | 不支持无 mask 的 flash attention | 编码器被切成 17 段分别编译，主机内存耗尽 | 支持无 mask flash attention 模式，排除出 gemma3n 模式 | 编码器 |
| 6 | 无 mask 时 SDPA 的 scale 传错位置 | 改完 #5 后输出又错（−143115） | 传全零 mask，再传 scale | 编码器 |
| 7 | 小图（< 20 个算子）被送进 `naive_compute` | 投影层报 `f32 != f16` | `is_naive` 只对无权重图或单算子图返回 true | 投影层 |
| 8 | 资源与配置 | 卡住 15 分钟后 `ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY`；调试启动 `0xc0000135` | `-c 4096 -np 1`；恢复 launch.json 的 `environment` 块 | 运行配置 |

---

## 3. 各缺口详解

### 缺口 1：静态路径只认识带 KV cache 的 LLM 图

**现象。** NPU 静态路径默认：每个图都有 KV cache 和位置输入 `inp_pos`，按 prefill chunk 切分 token，用 NPUW 编译并写入 NPU 模型缓存。编码器图不满足这些假设：

- 没有 KV cache，`compute_llm_params` 推不出 `n_heads_kv`。
- 内部有 3×3 池化，token 之间会混合，切 chunk 会算错。
- 投影层图连位置输入都没有，`get_inp_pos_tensor` 直接抛异常。

**修复**（[utils.cpp](../utils.cpp) `ov_graph_compute_static`）：

```cpp
const bool no_kv_cache = m_params.is_cacheless_attn ||
                         (m_params.n_heads_kv == -1 && m_params.state_size < 0 && !has_recurrent_state(cgraph));
const auto * inp_pos = no_kv_cache ? find_inp_pos_tensor(cgraph) : get_inp_pos_tensor(cgraph);
int64_t input_tokens = inp_pos != nullptr ? get_inp_pos_n_tokens(cgraph, inp_pos) : 1;
// 没有位置输入时，用 token id 的长度计数
...
if (no_kv_cache) {
    prefill_chunk_size = static_cast<int>(input_tokens);   // 一次推理全部 token
}
```

- 没有 KV cache、也没有循环状态的图，判定为 `no_kv_cache`。
- chunk 大小等于全部 token 数，一次推理完成，不切分。
- NPU 上不用 NPUW 编译，也不写模型缓存。新增 `GGML_OPENVINO_NPU_ENCODER_CONFIG` 单独调这类图的编译参数。
- 新增 `find_inp_pos_tensor`：找不到时返回 `nullptr`，不抛异常。原 `get_inp_pos_tensor` 改为调用它。
- `static_variant_keys` 里 KV slice 窗口的判断从 `is_cacheless_attn` 改为 `no_kv_cache`，这类图不生成 KV 窗口变体。

**结果。** 编码器图 1620 token 一次推理约 376 ms；投影层并入同一张图（见缺口 5、7）。

### 缺口 2：embd batch 的输入形状

**现象。** mtmd 把 180 行图像 embedding 作为单独的 ubatch 送进 LLM。这个 ubatch 没有 token id，LLM 图的输入和文本不同：

| 输入 | ggml 形状 | 原规则得到的静态形状 | 问题 |
|---|---|---|---|
| `inp_embd`（图像行） | `[1536, 180]` f32 | 兜底分支，按实际行数：`[1, 1, 180, 1536]` | 和 `inp_scale_rows` `[1, 1, C, 1]` 对不上；host 不按 chunk 切片；每种图像尺寸都要重编 LLM 图 |
| `inp_scale_rows` | `[1, 180]` f32 | `[1, 1, C, 1]` | 规则本身没问题，但需要 `inp_embd` 按同样的 C 对齐 |
| `token0`（per-layer embedding 用的 id 0） | `[1]` i32 | 当成 `inp_tok`：`[1, 1, 1, C]` | 只有 1 个元素却按 C 切片；本应 1 行广播到所有 token，变成了 C 行 |
| `per_layer_token_embd` 的 `get_rows` | 取 1 行 | 满足 host gather 条件，建一个 `[1, 1, C, 8960]` 的额外输入 | 同上，把广播误当成逐 token 取行 |

（C 为 prefill chunk 大小，decode 为 1。）

**修复：**

[ggml-decoder.h](../ggml-decoder.h) 新增两个识别规则：

```cpp
// inp_embd * inp_scale_rows
static bool is_inp_embd_rows(const ggml_tensor * tensor, const ggml_tensor * op) {
    return op->op == GGML_OP_MUL && tensor == op->src[0] && op->src[1] != nullptr &&
           is_inp_scale_rows(op->src[1], op) && tensor->op == GGML_OP_NONE &&
           (tensor->flags & GGML_TENSOR_FLAG_INPUT) && tensor->type == GGML_TYPE_F32;
}
// token0：1 个 id，查 1 行后广播
static bool is_inp_tok_broadcast(const ggml_tensor * tensor, const ggml_tensor * op) {
    return is_inp_tok(tensor, op) && ggml_nelements(tensor) == 1 && op->ne[1] == 1 &&
           strstr(op->name, "multimodal") != nullptr;
}
```

| 位置 | 改动 |
|---|---|
| [ggml-decoder.cpp](../ggml-decoder.cpp) `get_graph_input_shape` | 两条新规则排在 `is_inp_tok` 之前：`token0` 固定 `[1, 1, 1, 1]`；`inp_embd` 固定 `[1, 1, C, n_embd]`（decode 为 `[1, 1, 1, n_embd]`） |
| ggml-decoder.cpp `is_host_gather_rows` | 排除 `is_inp_tok_broadcast`，这一行留在图里用 `get_rows` 取 |
| [utils.cpp](../utils.cpp) `get_ov_input_tensor_static_prefill` | `inp_embd`：按 chunk 拷贝对应行，不足 C 的部分补 0；`token0`：原样送入 |
| utils.cpp `get_ov_input_tensor_static_decode` | `inp_embd`：只取当前那一行；`token0`：原样送入 |

**结果。** 180 行图像 embedding 填进 `[1, 1, 256, 1536]`，和文本 prefill 共用同一个 chunk 大小，一次推理约 467 ms。

### 缺口 3：naive 路径写回错误

**现象。** 当时投影层等小图走 `naive_compute`（逐算子翻译，每个节点都作为输出写回 ggml buffer）。编码器输出错误：224 px 合成图的 pooled 求和为 −180582，CPU 参考值是 −697228。

**原因：**
1. PERMUTE / TRANSPOSE 是源张量的跨步视图，源张量本身也会被写回。把视图的结果按连续数据写进视图地址，会打乱源 buffer。
2. 输出按名字顺序写回。ggml 分配器允许后面的节点复用前面已释放节点的 buffer；如果先写后面的节点、再写前面的节点，正确的值会被旧值覆盖。

**修复：**
- [ggml-decoder.cpp](../ggml-decoder.cpp) `compute_model_outputs`：naive 模式下 PERMUTE / TRANSPOSE 不作为输出写回。
- [utils.cpp](../utils.cpp) `naive_compute`：按节点在图中的顺序写回；只含视图类算子的图直接返回成功。

改完缺口 7 后模型图已不再走 naive 路径，这两处修复仍然保留，作用于无权重子图和 op test。

### 缺口 4：2D RoPE 的两个位置输入被映射成同一个名字

**现象。** 与缺口 3 同时出现，编码器输出错误。

**原因。** Gemma 4 编码器的 2D RoPE：前 32 维按 `pos_x` 旋转，后 32 维按 `pos_y` 旋转，是两个独立的位置输入。后端 `get_tensor_graph_input_ov_name` 把所有位置输入都命名为 `inp_pos`，于是两次旋转用的是同一组位置。

**修复**（[ggml-decoder.cpp](../ggml-decoder.cpp) `get_tensor_graph_input_ov_name`）：张量名本身就是 `inp_pos` 时照旧；否则，只要图中另一个 ROPE 用了不同的位置输入，就保留张量自己的名字（`pos_x`、`pos_y`）。

### 缺口 5：不支持无 mask 的 flash attention

**现象。** 编码器在 NPU 上被切成 17 个子图（warmup 时 33 个 split），每段单独编译，编译到后面主机内存耗尽。

**原因。** `is_supported_flash_attn_pattern` 只认 LLM 里 Q/K/V 来自 KV cache 视图或权重 reshape 的模式。编码器自注意力的 Q/K/V 是计算结果（RoPE、RMSNorm 输出），也没有 mask，被判定为不支持，于是每层的 FLASH_ATTN_EXT 都落到 CPU，图被切开。

**修复**（[ggml-openvino.cpp](../ggml-openvino.cpp)）：
- `is_supported_flash_attn_pattern`：没有 mask（`src[3] == nullptr`）且 Q/K/V 经 PERMUTE 来自计算结果时，接受。
- `is_gemma3n_flash_attn_pattern`：没有 mask 时直接返回 false。gemma3n 文本模型总是带 mask，无 mask 的一定是编码器，避免误走 gemma3n 的特殊处理。

**结果。** 编码器、池化、投影层成为一张完整的图（`graph splits = 1`）。

### 缺口 6：无 mask 时 SDPA 的 scale 没生效

**现象。** 改完缺口 5 后输出又错了（pooled 求和 −143115）。

**原因。** OpenVINO 的 `ScaledDotProductAttention` 没有 `(q, k, v, scale)` 这种 4 输入形式，第 4 个输入是 mask。原代码在无 mask 分支传了 `(q, k, v, scale_node, causal)`，scale 被当成了 mask，实际用的是默认缩放 $1/\sqrt{d_k}$。Gemma 4 编码器先对 Q、K 做 RMSNorm，scale 应为 1.0。

**修复**（[flash_attn_ext.cpp](../openvino/op/flash_attn_ext.cpp)）：

```cpp
auto zero_mask = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{0.0f});
auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, zero_mask, scale_node, causal);
```

### 缺口 7：小图被当成 op test 走 `naive_compute`

**现象。** NPU 在投影层图上报 `f32 != f16`。

**原因。** 原 `is_naive()` 规则是"少于 20 个算子或没有权重"。投影层不到 20 个算子，被送进 `naive_compute`，用 NPUW 编译；NPUW 把 f32 输出编成 f16 端口，NPU 拒绝绑定 f32 张量。根本问题是 `naive_compute` 本来只该给 op test 用。

**修复**（[utils.cpp](../utils.cpp) `is_naive`）：

```cpp
// 不计 VIEW / RESHAPE / PERMUTE / TRANSPOSE
return !has_weights || n_ops <= 1;
```

只有无权重的图（整图 op test）或只有 1 个实际算子的图（`test-backend-ops` 可能把单算子的权重放进 weights buffer）才走 naive。投影层改走缺口 1 的 `no_kv_cache` 路径，不经过 NPUW。之前在 `naive_compute` 调用处加的 NPU 特殊配置已删除。

### 缺口 8：资源与运行配置

| 现象 | 原因 | 处理 |
|---|---|---|
| 服务器卡住 15 分钟以上，之后报 `ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY` | 不是编译慢：单独跑编码器，编译加运行共 107 s，峰值 4.4 GB。用 `-c 8192` 和 4 个 slot 时，编码器编译前 LLM 已占约 12 GB。卡住推测是内存换页，没有直接测量 | 改用 `-c 4096 -np 1`（只改配置） |
| 调试启动时以 `0xc0000135` 退出 | launch.json 的 `environment` 块（含 `PATH`）被注释掉，找不到 OpenVINO DLL | 恢复该块 |

---

## 4. 结果

### 编码器精度（合成图，pooled 输出求和）

| 图片 | ggml CPU（参考） | OV CPU | NPU |
|---|---|---|---|
| 224 px | −697228 | −697219 | −697759（+0.08%） |
| 768 px | −11183297 | −11183282 | −11344995（+1.4%） |

修复过程中的 224 px NPU 值：缺口 3、4 修复前 −180582；缺口 5 修复后、缺口 6 修复前 −143115。

### 狗图端到端

**最新一次**（`f59c408a1` 构建，launch.json 的 Gemma4 vision NPU 配置，全 NPU，冷启动后第一个请求）：

| 指标 | 值 |
|---|---|
| 回答 | "a **Golden Retriever**" |
| prompt（197 token，其中 180 个图像 token） | 117 s，含编码器首次编译 |
| 解码 | 23.3 t/s |
| 峰值内存 | 10.63 GB |

**早期重测**（`8256cf4a8`，环境变量与 launch 调优配置不同，`-c 4096 -np 1 -b 3072 -ub 1024 -fa 1`，`temperature = 0`）：

| 配置 | prompt | 解码 | 峰值内存 | 回答 |
|---|---|---|---|---|
| 编码器在 CPU，LLM 在 NPU | 127.8 s | 13.25 t/s | 19.47 GB | 拉布拉多寻回犬（或相似品种） |
| 全 NPU | 164.7 s | 10.87 t/s | 19.98 GB | 同上，前 120 个字符逐字一致 |

- 两种配置的回答逐字一致，说明 NPU 编码器的精度足够。
- 早期重测回答是拉布拉多，其他几次（包括最新一次）是金毛。编码器放 CPU 也是拉布拉多，所以差异在 LLM 一侧；原因没查。
- 两组数据的环境变量不同，解码速度和内存不能直接对比。
- prompt 时间主要是首次编译：profiling 显示四次推理加起来只有约 1.2 s。

### op test

`test-backend-ops -o MUL_MAT`（OpenVINO CPU）通过 1165/1410，与改动前完全一致（失败的都是原有问题）。其他算子的 op test 没跑。

---

## 5. 调试方法

- **只跑编码器。** `enc_npu_probe.ps1` 用合成图片单独跑编码器，输出运行时间、峰值内存和 pooled 求和。求和值能快速判断编码器对不对（上面 −180582 / −143115 就是这样发现的）。
- **对比 OV CPU 与 ggml CPU。** OV CPU 正确而 NPU 错，说明是 NPU 编译 / 精度问题；OV CPU 也错，说明是翻译问题。
- **看 split 数。** `GGML_SCHED_DEBUG=1` 看图被切成几段。编码器被切成 17 / 33 段就说明有算子不被支持（缺口 5）。
- **`GGML_OPENVINO_PROFILING=1`。** 打印每次静态推理的图类型、token 数和 chunk 大小，确认编码器是 `no_kv_cache`、一次推理 1620 token，图像段在 LLM 里补齐到 256。

---

## 6. 使用方法

工作区 `.vscode/launch.json` 里的 Gemma4 vision NPU 配置：`-c 4096 -np 1 -b 3072 -ub 1024 -fa 1`，加 Gemma4 的 NPU 调优环境变量。启动后打开 http://127.0.0.1:8080 ，在网页里附上图片即可。

- 全 NPU：直接用这个配置。
- 编码器放 CPU：在 args 里加 `--no-mmproj-offload`。
- 编码器的 NPU 编译参数：`GGML_OPENVINO_NPU_ENCODER_CONFIG`（见 OpenVINO-ENV-VARS.md）。

---

## 7. 已知局限与后续

1. **`is_inp_tok_broadcast` 依赖张量名含 `multimodal`**，只适配 Gemma 4（gemma3n 写法相同，但没验证）。
2. **`is_inp_embd_rows` 原来只认 `MUL` 消费者。** Qwen3-VL 的 `inp_embd` 后面接 `VIEW`（deepstack），在 `f59c408a1` 里已扩展。
3. **多平面位置输入。** Gemma 4 的 `pos_x` / `pos_y` 各 1 个平面，不受影响；Qwen3-VL 的 4 平面 `positions` 在无 KV cache 图里偏移算错，也在 `f59c408a1` 里修复。
4. **2D RoPE 命名是启发式的**：只要另一个 ROPE 用了不同的位置输入，就保留原名。
5. **编译开销。** 编码器按确切的 patch 数编译，不写 NPU 模型缓存：每次启动、每换一种图片尺寸都要重新编译。可选方案：为编码器支持普通缓存目录、加载时预编译、或把 token 数补齐到少数几个尺寸。
6. **内存。** 一次推理全部 token，高分辨率图片时内存可能吃紧；默认 `-c 8192` + 4 slot 下没有空间编译编码器。
7. **精度。** 768 px 下 NPU 偏差 1.4%，没查原因（可能是后几层 f16 数值偏大）。
8. **测试与上游。** 先跑完整 `test-backend-ops`；之后拆成独立 PR（无 KV cache 静态路径、embd batch 形状、naive 写回、2D RoPE 命名、无 mask flash attention + SDPA scale、`is_naive`），并补充对应的 op test 用例。

---
---

<a id="english-version"></a>

# English version: enabling Gemma 4 vision on the OpenVINO NPU backend

> For the step-by-step shape derivation and what `inp_scale_rows` / `token0` mean, see the workspace notes `.vscode/summary-vision-model.md` (Chinese, not in the repo).

**Status:** the gemma-4-E2B LLM and its vision encoder (including pooling and projector) both run fully on the NPU, and the dog image is answered "a **Golden Retriever**". Keeping only the encoder on the CPU (`--no-mmproj-offload`) also works.

**Code:** llama.cpp commit `8256cf4a8 ggml-openvino: support gemma-4 vision encoder on NPU`, branch `xuejun/lenovo-gemma4-support`, on top of `0fd5b456b` (Q3_K support). 9 files, +162 / −21, all under `ggml/src/ggml-openvino/`. The later `f59c408a1` (Qwen3-VL) extends it; see [summary-qwen3vl-vision.md](summary-qwen3vl-vision.md). Both commits are pushed to `zhaixuejun1993/llama.cpp`.

**Models:** `gemma-4-E2B` LLM (Q4_0) + `mmproj-F16.gguf` (vision encoder + projector).

---

## 1. Background: how the vision model feeds the LLM

```mermaid
flowchart LR
  IMG["dog.jpg 700×577<br/>resized to 720×576"] --> ENC["vision encoder, 16 layers<br/>45×36 = 1620 patches<br/>2D RoPE (pos_x / pos_y)<br/>mask-less attention, no KV cache"]
  ENC --> POOL["3×3 average pooling<br/>15×12 = 180 tokens"] --> PROJ["projector 768 → 1536"]
  PROJ --> EMB["embd batch: inp_embd × inp_scale_rows<br/>+ token0 (for per-layer embedding)"] --> LLM["Gemma 4 LLM, 35 layers<br/>NPU static path"]
```

One image request runs these graphs on the NPU, in order:

| Order | Graph | Notes |
|---|---|---|
| 1 | LLM: leading 5 text tokens | Normal static prefill |
| 2 | Vision encoder + pooling + projector (one mmproj graph) | **No KV cache**; tokens mix (pooling), so it cannot be chunked |
| 3 | LLM: 180 image embedding rows | **embd batch**: no token ids, the input is embedding rows |
| 4 | LLM: trailing 12 text tokens, then decode | Normal static prefill / decode |

Steps 2 and 3 are graphs the original backend had never seen; every gap is in one of them.

---

## 2. Gap overview

The NPU static path of the original OpenVINO backend was designed around LLM text graphs. In the order they were hit during enabling:

| # | Gap | Symptom | Fix | Graph |
|---|---|---|---|---|
| 1 | Static path assumes every graph has a KV cache and `inp_pos` | Encoder / projector graphs cannot run | Recognise `no_kv_cache` graphs: one inference of all tokens, no NPUW, no model cache, positions optional | Encoder, projector |
| 2 | No static shape rules for embd batch inputs | Wrong shapes when image embeddings enter the LLM | Add `is_inp_embd_rows`, `is_inp_tok_broadcast` | LLM image segment |
| 3 | Naive-path write-back bugs | Wrong encoder output (pooled sum −180582, reference −697228) | Skip PERMUTE/TRANSPOSE write-back, write back in graph order | Small graphs on the naive path at the time |
| 4 | The two 2D RoPE position inputs share one name | Same | Keep their own names when there are several position inputs | Encoder |
| 5 | Mask-less flash attention unsupported | Encoder split into 17 subgraphs compiled separately; host memory exhausted | Support the mask-less flash attention pattern, exclude it from the gemma3n pattern | Encoder |
| 6 | SDPA scale passed in the wrong slot without a mask | Wrong output again after #5 (−143115) | Pass a zero mask, then the scale | Encoder |
| 7 | Small graphs (< 20 ops) sent to `naive_compute` | Projector fails with `f32 != f16` | `is_naive` only for weight-less or single-op graphs | Projector |
| 8 | Resources and configuration | Hang for 15+ min then `ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY`; debug launch exits `0xc0000135` | `-c 4096 -np 1`; restore the launch.json `environment` block | Run configuration |

---

## 3. Gaps in detail

### Gap 1: the static path only knew LLM graphs with a KV cache

**Symptom.** The NPU static path assumed every graph has a KV cache and a position input `inp_pos`, splits tokens into prefill chunks, compiles with NPUW and writes the NPU model cache. The encoder graph breaks all of these:

- No KV cache, so `compute_llm_params` cannot derive `n_heads_kv`.
- 3×3 pooling mixes tokens, so chunking would compute the wrong result.
- The projector graph has no position input at all, and `get_inp_pos_tensor` throws.

**Fix** (`ov_graph_compute_static` in [utils.cpp](../utils.cpp)):

```cpp
const bool no_kv_cache = m_params.is_cacheless_attn ||
                         (m_params.n_heads_kv == -1 && m_params.state_size < 0 && !has_recurrent_state(cgraph));
const auto * inp_pos = no_kv_cache ? find_inp_pos_tensor(cgraph) : get_inp_pos_tensor(cgraph);
int64_t input_tokens = inp_pos != nullptr ? get_inp_pos_n_tokens(cgraph, inp_pos) : 1;
// without positions, the token ids (if any) give the token count
...
if (no_kv_cache) {
    prefill_chunk_size = static_cast<int>(input_tokens);   // all tokens in one inference
}
```

- A graph with neither a KV cache nor recurrent state is `no_kv_cache`.
- The chunk size equals the full token count: one inference, no chunking.
- On NPU it is compiled without NPUW and not written to the model cache. The new `GGML_OPENVINO_NPU_ENCODER_CONFIG` sets the compile config for these graphs only.
- New `find_inp_pos_tensor` returns `nullptr` when there is no position input instead of throwing; `get_inp_pos_tensor` now calls it.
- In `static_variant_keys`, the KV-slice window check uses `no_kv_cache` instead of `is_cacheless_attn`, so these graphs get no KV-window variants.

**Result.** The 1620-token encoder graph runs in one inference of about 376 ms; the projector is merged into the same graph (see gaps 5 and 7).

### Gap 2: embd batch input shapes

**Symptom.** mtmd sends the 180 image embedding rows to the LLM as a separate ubatch with no token ids, so the LLM graph inputs differ from text:

| Input | ggml shape | Static shape under the old rules | Problem |
|---|---|---|---|
| `inp_embd` (image rows) | `[1536, 180]` f32 | Fallback, actual row count: `[1, 1, 180, 1536]` | Mismatches `inp_scale_rows` `[1, 1, C, 1]`; host does not slice it per chunk; every image size recompiles the LLM graph |
| `inp_scale_rows` | `[1, 180]` f32 | `[1, 1, C, 1]` | Rule is fine, but `inp_embd` must align to the same C |
| `token0` (id 0 for the per-layer embedding) | `[1]` i32 | Treated as `inp_tok`: `[1, 1, 1, C]` | Has 1 element but gets sliced per chunk; meant to gather 1 row and broadcast, it became C rows |
| `get_rows` on `per_layer_token_embd` | Gathers 1 row | Qualifies for host gather, creating an extra `[1, 1, C, 8960]` input | Same: broadcast mistaken for per-token gather |

(C is the prefill chunk size; 1 for decode.)

**Fix:**

Two new rules in [ggml-decoder.h](../ggml-decoder.h):

```cpp
// inp_embd * inp_scale_rows
static bool is_inp_embd_rows(const ggml_tensor * tensor, const ggml_tensor * op) {
    return op->op == GGML_OP_MUL && tensor == op->src[0] && op->src[1] != nullptr &&
           is_inp_scale_rows(op->src[1], op) && tensor->op == GGML_OP_NONE &&
           (tensor->flags & GGML_TENSOR_FLAG_INPUT) && tensor->type == GGML_TYPE_F32;
}
// token0: one id, gathered once and broadcast
static bool is_inp_tok_broadcast(const ggml_tensor * tensor, const ggml_tensor * op) {
    return is_inp_tok(tensor, op) && ggml_nelements(tensor) == 1 && op->ne[1] == 1 &&
           strstr(op->name, "multimodal") != nullptr;
}
```

| Location | Change |
|---|---|
| `get_graph_input_shape` in [ggml-decoder.cpp](../ggml-decoder.cpp) | Both rules are checked before `is_inp_tok`: `token0` fixed to `[1, 1, 1, 1]`; `inp_embd` fixed to `[1, 1, C, n_embd]` (decode `[1, 1, 1, n_embd]`) |
| ggml-decoder.cpp `is_host_gather_rows` | Excludes `is_inp_tok_broadcast`; that row is gathered in the graph with `get_rows` |
| `get_ov_input_tensor_static_prefill` in [utils.cpp](../utils.cpp) | `inp_embd`: copy the chunk's rows, zero-pad up to C; `token0`: passed as is |
| utils.cpp `get_ov_input_tensor_static_decode` | `inp_embd`: take only the current row; `token0`: passed as is |

**Result.** The 180 image rows fill `[1, 1, 256, 1536]` and share the text prefill chunk size; one inference takes about 467 ms.

### Gap 3: naive-path write-back errors

**Symptom.** Small graphs such as the projector were then on `naive_compute` (op-by-op translation, every node written back to its ggml buffer as an output). Encoder output was wrong: the pooled sum for a 224 px synthetic image was −180582 against a CPU reference of −697228.

**Cause:**
1. PERMUTE / TRANSPOSE are strided views of their source, and the source itself is also written back. Writing the view's result contiguously into the view address scrambles the source buffer.
2. Outputs were written back in name order. The ggml allocator lets a later node reuse the buffer of a dead earlier node; writing the later node first and the earlier one second overwrites the correct value with a stale one.

**Fix:**
- `compute_model_outputs` in [ggml-decoder.cpp](../ggml-decoder.cpp): in naive mode, PERMUTE / TRANSPOSE are not written back.
- `naive_compute` in [utils.cpp](../utils.cpp): write back in graph order; a graph of view ops only returns success immediately.

After gap 7, model graphs no longer take the naive path, but both fixes stay for weight-less subgraphs and op tests.

### Gap 4: the two 2D RoPE position inputs mapped to one name

**Symptom.** Appeared together with gap 3: wrong encoder output.

**Cause.** Gemma 4's encoder 2D RoPE rotates the first 32 dims by `pos_x` and the last 32 by `pos_y`, two separate position inputs. `get_tensor_graph_input_ov_name` named every position input `inp_pos`, so both rotations used the same positions.

**Fix** (`get_tensor_graph_input_ov_name` in [ggml-decoder.cpp](../ggml-decoder.cpp)): a tensor already named `inp_pos` keeps that name; otherwise, if another ROPE in the graph uses a different position input, the tensor keeps its own name (`pos_x`, `pos_y`).

### Gap 5: mask-less flash attention unsupported

**Symptom.** The encoder was split into 17 subgraphs on NPU (33 splits at warmup), each compiled separately, until host memory ran out.

**Cause.** `is_supported_flash_attn_pattern` only accepted the LLM patterns where Q/K/V come from KV-cache views or weight reshapes. In encoder self-attention, Q/K/V are computed tensors (RoPE / RMSNorm outputs) and there is no mask, so it was rejected; every layer's FLASH_ATTN_EXT fell to the CPU and the graph was split.

**Fix** ([ggml-openvino.cpp](../ggml-openvino.cpp)):
- `is_supported_flash_attn_pattern`: accept it when there is no mask (`src[3] == nullptr`) and Q/K/V come from a computed tensor through a PERMUTE.
- `is_gemma3n_flash_attn_pattern`: return false without a mask. The gemma3n text model always has a mask, so mask-less attention is an encoder's; this avoids the gemma3n special handling.

**Result.** Encoder, pooling and projector form one complete graph (`graph splits = 1`).

### Gap 6: SDPA scale not applied without a mask

**Symptom.** After gap 5, the output was wrong again (pooled sum −143115).

**Cause.** OpenVINO's `ScaledDotProductAttention` has no 4-input `(q, k, v, scale)` form; the 4th input is the mask. The mask-less branch passed `(q, k, v, scale_node, causal)`, so the scale was taken as the mask and the default $1/\sqrt{d_k}$ scaling applied. Gemma 4's encoder RMSNorms Q and K first and needs scale 1.0.

**Fix** ([flash_attn_ext.cpp](../openvino/op/flash_attn_ext.cpp)):

```cpp
auto zero_mask = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, std::vector<float>{0.0f});
auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, zero_mask, scale_node, causal);
```

### Gap 7: small graphs treated as op tests on `naive_compute`

**Symptom.** NPU failed on the projector graph with `f32 != f16`.

**Cause.** The old `is_naive()` rule was "fewer than 20 ops, or no weights". The projector has fewer than 20 ops, so it went to `naive_compute` and was compiled with NPUW; NPUW compiled the f32 output as an f16 port, and the NPU refused to bind the f32 tensor. The underlying problem is that `naive_compute` is meant for op tests only.

**Fix** (`is_naive` in [utils.cpp](../utils.cpp)):

```cpp
// VIEW / RESHAPE / PERMUTE / TRANSPOSE are not counted
return !has_weights || n_ops <= 1;
```

Only weight-less graphs (whole-graph op tests) or graphs with a single real op (`test-backend-ops` may put a single op's weight in a weights buffer) take the naive path. The projector now takes the `no_kv_cache` path from gap 1, without NPUW. The NPU-specific config previously added at the `naive_compute` call site was removed.

### Gap 8: resources and run configuration

| Symptom | Cause | Action |
|---|---|---|
| Server hangs 15+ min, then `ZE_RESULT_ERROR_OUT_OF_HOST_MEMORY` | Not slow compilation: the encoder alone compiles and runs in 107 s with a 4.4 GB peak. With `-c 8192` and 4 slots, the LLM already uses about 12 GB before the encoder compiles. The hang is presumably paging; not measured directly | Use `-c 4096 -np 1` (config only) |
| Debug launch exits with `0xc0000135` | The launch.json `environment` block (with `PATH`) was commented out, so the OpenVINO DLLs were not found | Restore the block |

---

## 4. Results

### Encoder accuracy (synthetic images, sum of the pooled output)

| Image | ggml CPU (reference) | OV CPU | NPU |
|---|---|---|---|
| 224 px | −697228 | −697219 | −697759 (+0.08%) |
| 768 px | −11183297 | −11183282 | −11344995 (+1.4%) |

224 px NPU values during the fixes: −180582 before gaps 3 and 4; −143115 after gap 5 but before gap 6.

### Dog image end to end

**Latest run** (`f59c408a1` build, the launch.json Gemma4 vision NPU config, all NPU, first request after a cold start):

| Metric | Value |
|---|---|
| Answer | "a **Golden Retriever**" |
| Prompt (197 tokens, 180 of them image) | 117 s, including the first encoder compile |
| Decode | 23.3 t/s |
| Peak memory | 10.63 GB |

**Earlier retest** (`8256cf4a8`, environment variables differ from the tuned launch config; `-c 4096 -np 1 -b 3072 -ub 1024 -fa 1`, `temperature = 0`):

| Configuration | Prompt | Decode | Peak memory | Answer |
|---|---|---|---|---|
| Encoder on CPU, LLM on NPU | 127.8 s | 13.25 t/s | 19.47 GB | Labrador Retriever (or similar breed) |
| All NPU | 164.7 s | 10.87 t/s | 19.98 GB | Same; first 120 characters identical |

- The two configurations answer word for word the same, so the NPU encoder is accurate enough.
- The earlier retest said Labrador; other runs, including the latest, said Golden Retriever. With the encoder on CPU it was also Labrador, so the difference is on the LLM side; the cause was not investigated.
- The two data sets use different environment variables, so decode speed and memory are not directly comparable.
- Prompt time is mostly first-time compilation: profiling shows the four inferences add up to only about 1.2 s.

### Op tests

`test-backend-ops -o MUL_MAT` (OpenVINO CPU) passes 1165/1410, exactly as before the change (all failures pre-existing). Op tests for other ops were not run.

---

## 5. Debugging method

- **Run the encoder alone.** `enc_npu_probe.ps1` runs only the encoder on a synthetic image and prints run time, peak memory and the pooled sum. The sum quickly tells whether the encoder is right (that is how −180582 and −143115 were found).
- **Compare OV CPU with ggml CPU.** If OV CPU is right and NPU is wrong, it is an NPU compile / precision issue; if OV CPU is also wrong, it is a translation issue.
- **Check the split count.** `GGML_SCHED_DEBUG=1` shows how many pieces the graph is split into. An encoder split into 17 / 33 pieces means an unsupported op (gap 5).
- **`GGML_OPENVINO_PROFILING=1`.** Prints each static inference's graph kind, token count and chunk size, confirming the encoder is `no_kv_cache` with one 1620-token inference and the image segment is padded to 256 in the LLM.

---

## 6. How to run

The Gemma4 vision NPU configuration in the workspace `.vscode/launch.json`: `-c 4096 -np 1 -b 3072 -ub 1024 -fa 1` plus the Gemma4 NPU tuning environment variables. After it starts, open http://127.0.0.1:8080 and attach an image in the web UI.

- All NPU: use the configuration as is.
- Encoder on CPU: add `--no-mmproj-offload` to args.
- Encoder NPU compile config: `GGML_OPENVINO_NPU_ENCODER_CONFIG` (see OpenVINO-ENV-VARS.md).

---

## 7. Known limitations and next steps

1. **`is_inp_tok_broadcast` relies on the tensor name containing `multimodal`**, so it only fits Gemma 4 (gemma3n uses the same pattern but is untested).
2. **`is_inp_embd_rows` originally accepted only a `MUL` consumer.** Qwen3-VL's `inp_embd` is consumed by a `VIEW` (deepstack); this was extended in `f59c408a1`.
3. **Multi-plane position inputs.** Gemma 4's `pos_x` / `pos_y` have one plane each and are unaffected; Qwen3-VL's 4-plane `positions` had a wrong plane offset in graphs without a KV cache, also fixed in `f59c408a1`.
4. **2D RoPE naming is heuristic:** a position input keeps its own name whenever another ROPE uses a different position input.
5. **Compile cost.** The encoder is compiled for the exact patch count and not written to the NPU model cache, so every server start and every new image size recompiles. Options: a plain cache directory for the encoder, precompiling at load time, or padding token counts to a few sizes.
6. **Memory.** All tokens run in one inference, which may be tight for high-resolution images; with the default `-c 8192` and 4 slots there is no room to compile the encoder.
7. **Accuracy.** The 1.4% NPU deviation at 768 px is not investigated (possibly large f16 values in later layers).
8. **Tests and upstreaming.** Run the full `test-backend-ops`; then split into separate PRs (no-KV-cache static path, embd batch shapes, naive write-back, 2D RoPE naming, mask-less flash attention + SDPA scale, `is_naive`) and add op test cases for them.
