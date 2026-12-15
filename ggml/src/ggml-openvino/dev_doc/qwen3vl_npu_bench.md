# Qwen3-VL 4B 在 NPU 上跑 llama-server：从编译到出表

目标：从源码编译 OpenVINO 和 llama.cpp（OpenVINO 后端），用 llama-server 加载 Qwen3-VL 4B 视觉模型，再送入不同尺寸的图片，得到下面这张表（KV_SLICE=256 + NPU_DECODE_UNFOLD=1）。

| 长边 px | prompt token | 全 NPU prefill 耗时（含编码器编译） | 全 NPU decode t/s | 编码器在 CPU 时 prefill 耗时 | 编码器在 CPU 时 decode t/s |
|---|---|---|---|---|---|
| 纯文本 | 14 | 0.5 s | **23.97** | 0.5 s | **23.96** |
| 128 | 25 | 150.1 s | **23.80** | 139.2 s | **23.91** |
| 256 | 68 | 19.2 s | **23.97** | 2.0 s | 21.54 |
| 512 | 220 | 60.9 s | **23.03** | 4.5 s | **22.51** |
| 768 | 492 | 363.8 s | 21.37 | 195.5 s | 21.32 |

以下路径都相对于工作区根目录 `xuejun-dev\`，命令在 Windows PowerShell 5.1 中执行。

---

## 0. 环境与版本

| 项 | 值 |
|---|---|
| 系统 | Windows，Intel NPU（驱动 `npu_level_zero_umd.dll` 32.0.201.14231） |
| 编译工具 | VS 2022（含 x64 C++ 工具集）、`cmake`、`ninja`、`git`，都在 PATH 中 |
| Python | 3.14，用 `.venv-genai`（需装 `pillow`，用于生成不同尺寸的图片） |
| OpenVINO | `openvino/`，分支 `xuejun/fix-npuw-issue`（`f5f4e11a`），远端 github.com/zhaixuejun1993/openvino |
| llama.cpp | `llama.cpp/`，分支 `xuejun/lenovo-gemma4-support`（`2ff91babb`），远端 github.com/zhaixuejun1993/llama.cpp |
| OpenCL | 头文件放 `opencl-sdk\include\CL\`（见 3.1）；导入库 `openvino\bin\intel64\Release\OpenCL.lib` 由第 2 步产生 |

llama.cpp 必须包含下面三个提交：

- `f59c408a1` ggml-openvino: support qwen3-vl vision on NPU
- `9c8c49458` ggml-openvino: recompile the NPU encoder when its input shape changes（换图片尺寸时重新编译编码器，否则会失败）
- `2ff91babb` ggml-openvino: pick the NPU decode KV window from the KV rows written（按实际写入的 KV 行数选窗口，否则 768 px 在 kv256 下只输出 2–4 个 token 就停）

## 1. 获取源码

```powershell
cd C:\Users\Administrator\Desktop\xuejun-dev
git clone -b xuejun/fix-npuw-issue https://github.com/zhaixuejun1993/openvino.git openvino
git -C openvino submodule update --init --recursive
git clone -b xuejun/lenovo-gemma4-support https://github.com/zhaixuejun1993/llama.cpp.git llama.cpp
git -C llama.cpp log --oneline -3    # 确认最上面是 2ff91babb / 9c8c49458 / f59c408a1
```

## 2. 编译并安装 OpenVINO

### 2.1 准备 pip 约束

OpenVINO 编译时会构建 Python wheel，这一步要先设置 pip：

- pip 默认会拉 setuptools ≥ 82。
- 依赖冲突时 pip 会输出 "ERROR: dependency resolver"，MSBuild 会把这一行当成编译错误。

```powershell
cd C:\Users\Administrator\Desktop\xuejun-dev
$ws = $PWD.Path
$env:PIP_NO_WARN_CONFLICTS = "1"
$c = Join-Path $env:TEMP "ov_wheel_pip_constraint.txt"
Set-Content -Path $c -Value "setuptools<82" -Encoding ASCII
$env:PIP_CONSTRAINT = $c
$env:PIP_BUILD_CONSTRAINT = $c
```

### 2.2 配置、编译、安装

使用 Visual Studio 2022 生成器（x64），打开 CPU/GPU/NPU 三个插件和 samples：

```powershell
cmake -G "Visual Studio 17 2022" -A x64 -S openvino -B openvino-build `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_INSTALL_PREFIX="$ws\ov-install-dir" `
  -DENABLE_INTEL_CPU=ON -DENABLE_INTEL_GPU=ON -DENABLE_INTEL_NPU=ON `
  -DENABLE_SAMPLES=ON
cmake --build openvino-build --config Release --parallel $env:NUMBER_OF_PROCESSORS
cmake --install openvino-build --config Release --prefix "$ws\ov-install-dir"
```

- `-G` 只在第一次配置时有效。要换生成器，需先删掉 `openvino-build\CMakeCache.txt`。
- 编译产物在 `openvino\bin\intel64\Release\`，其中的 `OpenCL.lib` 在第 3 步会用到。
- 安装后要有：
  - `ov-install-dir\runtime\cmake\OpenVINOConfig.cmake`
  - `ov-install-dir\runtime\bin\intel64\Release\`
  - `ov-install-dir\samples\cpp\CMakeLists.txt`

### 2.3 用 hello_query_device 检查设备

用安装目录编译 sample 并运行：

```powershell
$env:OpenVINO_DIR = "$ws\ov-install-dir\runtime\cmake"
$env:TBB_DIR = "$ws\ov-install-dir\runtime\3rdparty\tbb\lib\cmake\TBB"
$env:PATH = "$ws\ov-install-dir\runtime\bin\intel64\Release;$ws\ov-install-dir\runtime\3rdparty\tbb\bin;$env:PATH"
cmake -G "Visual Studio 17 2022" -A x64 -S ov-install-dir\samples\cpp -B openvino-build\verify_samples `
  -DOpenVINO_DIR="$env:OpenVINO_DIR" -DCMAKE_DISABLE_FIND_PACKAGE_PkgConfig=ON
cmake --build openvino-build\verify_samples --config Release --target hello_query_device
$exe = Get-ChildItem openvino-build\verify_samples -Recurse -Filter hello_query_device.exe | Select-Object -First 1
& $exe.FullName 2>&1 | Select-String '^\[ INFO \] [A-Z]+(\.\d+)?\s*$'
```

输出里要同时出现 `CPU`、`GPU`（或 `GPU.0`）和 `NPU`。没有 `NPU` 时，先检查 NPU 驱动，后面的步骤不要继续。

## 3. 编译 llama.cpp（OpenVINO 后端）

### 3.1 准备 OpenCL 头文件

`cl.h` 和 `cl2.hpp` 必须放在同一个 include 根目录下。可以从 OpenVINO 源码树中复制：

```powershell
New-Item -ItemType Directory -Force opencl-sdk\include\CL | Out-Null
Copy-Item openvino\thirdparty\ocl\cl_headers\CL\* opencl-sdk\include\CL\ -Recurse -Force
Copy-Item openvino\thirdparty\ocl\clhpp_headers\include\CL\* opencl-sdk\include\CL\ -Force
Test-Path opencl-sdk\include\CL\cl.h, opencl-sdk\include\CL\cl2.hpp, openvino\bin\intel64\Release\OpenCL.lib   # 都应为 True
```

### 3.2 加载 MSVC 环境

这一步要用 Ninja，而 Ninja 需要 `cl.exe` 在 PATH 中。在当前 PowerShell 里导入 `vcvars64.bat` 的环境变量：

```powershell
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * `
  -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && set" | ForEach-Object {
  if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2] }
}
Get-Command cmake, ninja, cl | Select-Object Name, Source   # 三个都要能找到
```

### 3.3 配置并编译

```powershell
$env:OpenVINO_DIR = "$ws\ov-install-dir\runtime\cmake"
$env:TBB_DIR = "$ws\ov-install-dir\runtime\3rdparty\tbb\lib\cmake\TBB"
cmake -G Ninja -S llama.cpp -B llama.cpp\build `
  -DCMAKE_BUILD_TYPE=Release `
  -DGGML_OPENVINO=ON `
  -DOpenVINO_DIR="$ws\ov-install-dir\runtime\cmake" `
  -DOpenCL_INCLUDE_DIR="$ws\opencl-sdk\include" `
  -DOpenCL_LIBRARY="$ws\openvino\bin\intel64\Release\OpenCL.lib"
cmake --build llama.cpp\build --config Release --parallel $env:NUMBER_OF_PROCESSORS --target ggml-openvino llama-server llama-simple
```

- 产物在 `llama.cpp\build\bin\`，主要是 `llama-server.exe`、`llama-simple.exe` 和 `ggml-openvino.dll`。
- 以后只改了 `llama.cpp\ggml\src\ggml-openvino` 时，只需重新执行最后一条 `cmake --build`（增量编译）。

### 3.4 设置运行时 PATH

这个 PATH 后面运行 llama-server 时也要用：

```powershell
$env:PATH = "$ws\llama.cpp\build\bin;$ws\ov-install-dir\runtime\bin\intel64\Release;$ws\ov-install-dir\runtime\3rdparty\tbb\bin;$ws\openvino\bin\intel64\Release;$env:PATH"
```

### 3.5 检查后端确实跑在 NPU 上

设备不可用时，后端会**静默回退到 CPU**，所以必须检查日志：

```powershell
Get-ChildItem env: | Where-Object Name -like 'GGML_OPENVINO_*' | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:GGML_OPENVINO_DEVICE = "NPU"
llama.cpp\build\bin\llama-simple.exe -m 0-new-native-genai-files\models\unsloth-qwen3vl\Qwen3-VL-4B-Instruct-Q4_K_M.gguf -n 20 "Who are you?" 2> llama_simple_verify.err.txt
Select-String -Path llama_simple_verify.err.txt -Pattern 'OpenVINO: using device|decoded \d+ tokens'
Remove-Item env:GGML_OPENVINO_DEVICE
```

输出中要有以下两行：

- `OpenVINO: using device NPU`
- `decoded N tokens`（N > 0）

这一步要用第 4 节下载的模型，可以等模型下载好后再做。

## 4. 下载模型

把以下两个文件放到 `0-new-native-genai-files\models\unsloth-qwen3vl\`（来自 Hugging Face 仓库 `unsloth/Qwen3-VL-4B-Instruct-GGUF`）：

| 文件 | 大小 | 作用 |
|---|---|---|
| `Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | 2,497,282,336 B | 语言模型（LLM） |
| `mmproj-F16.gguf` | 836,180,640 B | 视觉编码器 |

```powershell
.venv-genai\Scripts\huggingface-cli.exe download unsloth/Qwen3-VL-4B-Instruct-GGUF Qwen3-VL-4B-Instruct-Q4_K_M.gguf mmproj-F16.gguf --local-dir 0-new-native-genai-files\models\unsloth-qwen3vl
```

## 5. 准备不同尺寸的图片请求

准备一张原图 `dog.jpg`（这里用的是 700×577 的黄色拉布拉多照片）。下面的命令把它按长边等比缩放到 128/256/512/768 px（BICUBIC 插值，存成 JPEG，质量 95），再把每张图用 base64 编码，写成 OpenAI 格式的请求 `qwen3vl_sweep\req_<长边>.json`。

```powershell
New-Item -ItemType Directory -Force qwen3vl_sweep | Out-Null
@'
import base64, io, json, sys
from PIL import Image
img = Image.open(sys.argv[1]).convert("RGB")
w0, h0 = img.size
for e in [int(x) for x in sys.argv[2:]]:
    s = e / max(w0, h0)
    im = img.resize((max(1, round(w0 * s)), max(1, round(h0 * s))), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=95)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    req = {"temperature": 0, "max_tokens": 128, "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": "What is in this picture?"}]}]}
    json.dump(req, open(f"qwen3vl_sweep/req_{e}.json", "w", encoding="utf-8"))
    print(f"req_{e}.json", im.size)
'@ | .venv-genai\Scripts\python.exe - dog.jpg 128 256 512 768
```

输出应为：`req_128.json (128, 106)`、`req_256.json (256, 211)`、`req_512.json (512, 422)`、`req_768.json (768, 633)`。

## 6. 手动启动 llama-server（可选，便于理解）

下面的配置与 `.vscode\launch.json` 中的 "llama-server Qwen3-VL 4B vision (OpenVINO NPU, no cache)" 一致：

```powershell
Get-ChildItem env: | Where-Object Name -like 'GGML_OPENVINO_*' | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:GGML_OPENVINO_DEVICE = "NPU"
$env:GGML_OPENVINO_PREFILL_CHUNK_SIZE = "512"
$env:GGML_OPENVINO_NPU_HOST_GATHER = "1"
$env:GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT = "q8_0_c"
$env:GGML_OPENVINO_LAZY_HOST_THRESHOLD_MB = "128"
$env:GGML_OPENVINO_REDUCE_COMPILE_MEM = "1"
$env:GGML_OPENVINO_KV_ONLY_PREFILL = "1"
$env:GGML_OPENVINO_KV_SLICE = "256"            # decode KV 窗口 256/512/1024/2048/4096
$env:GGML_OPENVINO_NPU_DECODE_UNFOLD = "1"     # decode 每层一个 infer request，约 18.5 -> 24 t/s

$m = "0-new-native-genai-files\models\unsloth-qwen3vl"
llama.cpp\build\bin\llama-server.exe -m "$m\Qwen3-VL-4B-Instruct-Q4_K_M.gguf" --mmproj "$m\mmproj-F16.gguf" `
  -c 4096 -np 1 -b 3072 -ub 1024 -fa 1 --ctx-checkpoints 0 --cache-ram 0 --reasoning off --port 8080
# 编码器放 CPU：追加 --no-mmproj-offload
# 查看每个模型的编译耗时：追加 -lv 4，日志中搜索 "model of KV window"
```

- 启动时，预热会编译文本图的 5 个 decode 模型和 256 窗口的 prefill 模型，约 140–150 s。等 `/health` 返回 `ok` 后再发请求。
- 另开一个终端发请求，从返回的 `timings` 中读取数据：

```powershell
$r = Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json' -InFile qwen3vl_sweep\req_256.json -TimeoutSec 1800
$r.timings | Select-Object prompt_n, cache_n, prompt_ms, predicted_n, predicted_per_second
$r.choices[0].message.content
```

## 7. 出表

### 7.1 定义测试流程

下面的 `$sweep` 每次执行会完成以下步骤：

1. 清掉所有 `GGML_OPENVINO_*`，按第 6 节重新设置。
2. 在后台启动 llama-server。
3. 等 `/health` 返回 `ok`（启动时的预热编译约 140–150 s）。
4. 在**同一个 server 进程**里依次发送：纯文本 → 128 → 256 → 512 → 768 px 图片请求。
5. 记录每个请求的 `timings`，关闭 server，把结果写成 CSV。

先在当前 PowerShell 中执行：

```powershell
$ws = "C:\Users\Administrator\Desktop\xuejun-dev"
cd $ws
$env:PATH = "$ws\llama.cpp\build\bin;$ws\ov-install-dir\runtime\bin\intel64\Release;$ws\ov-install-dir\runtime\3rdparty\tbb\bin;$ws\openvino\bin\intel64\Release;$env:PATH"

$sweep = {
  param([string]$Out, [switch]$CpuEncoder)
  # 1. 环境变量（与第 6 节相同）
  Get-ChildItem env: | Where-Object Name -like 'GGML_OPENVINO_*' | ForEach-Object { Remove-Item "env:$($_.Name)" }
  $env:GGML_OPENVINO_DEVICE = "NPU"
  $env:GGML_OPENVINO_PREFILL_CHUNK_SIZE = "512"
  $env:GGML_OPENVINO_NPU_HOST_GATHER = "1"
  $env:GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT = "q8_0_c"
  $env:GGML_OPENVINO_LAZY_HOST_THRESHOLD_MB = "128"
  $env:GGML_OPENVINO_REDUCE_COMPILE_MEM = "1"
  $env:GGML_OPENVINO_KV_ONLY_PREFILL = "1"
  $env:GGML_OPENVINO_KV_SLICE = "256"
  $env:GGML_OPENVINO_NPU_DECODE_UNFOLD = "1"

  # 2. 后台启动 llama-server（编码器放 CPU 时加 --no-mmproj-offload）
  $m = "$ws\0-new-native-genai-files\models\unsloth-qwen3vl"
  $a = "-m `"$m\Qwen3-VL-4B-Instruct-Q4_K_M.gguf`" --mmproj `"$m\mmproj-F16.gguf`" -c 4096 -np 1 -b 3072 -ub 1024 -fa 1 --ctx-checkpoints 0 --cache-ram 0 --reasoning off --port 8080"
  if ($CpuEncoder) { $a += " --no-mmproj-offload" }
  $p = Start-Process "$ws\llama.cpp\build\bin\llama-server.exe" -ArgumentList $a -PassThru -WindowStyle Hidden `
         -RedirectStandardError "$ws\qwen3vl_sweep\$Out.log" -RedirectStandardOutput "$ws\qwen3vl_sweep\$Out.log.out"
  try {
    # 3. 等待就绪（最多约 10 分钟）
    $ok = $false
    for ($i = 0; $i -lt 300 -and -not $p.HasExited; $i++) {
      try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 2).status -eq 'ok') { $ok = $true; break } } catch {}
      Start-Sleep 2
    }
    if (-not $ok) { throw "llama-server not ready, see qwen3vl_sweep\$Out.log" }

    # 4. 纯文本 + 各尺寸图片，按顺序发送
    $text = '{"messages":[{"role":"user","content":"What is in this picture?"}],"temperature":0,"max_tokens":128}'
    $rows = foreach ($k in @('text', '128', '256', '512', '768')) {
      $q = @{ Uri = 'http://127.0.0.1:8080/v1/chat/completions'; Method = 'Post'; ContentType = 'application/json'; TimeoutSec = 1800 }
      if ($k -eq 'text') { $q.Body = $text } else { $q.InFile = "$ws\qwen3vl_sweep\req_$k.json" }
      $r = Invoke-RestMethod @q
      $t = $r.timings
      $ans = $r.choices[0].message.content -replace '\s+', ' '
      [pscustomobject]@{
        req = $k; prompt_n = $t.prompt_n; cache_n = $t.cache_n; prompt_s = [math]::Round($t.prompt_ms / 1000, 1)
        pred_n = $t.predicted_n; decode_tps = [math]::Round($t.predicted_per_second, 2)
        answer = $ans.Substring(0, [math]::Min(60, $ans.Length))
      }
    }
    # 5. 保存结果
    $rows | Export-Csv "$ws\qwen3vl_sweep\$Out.csv" -NoTypeInformation
    $rows | Format-Table -AutoSize | Out-String -Width 200
  } finally {
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    Get-ChildItem env: | Where-Object Name -like 'GGML_OPENVINO_*' | ForEach-Object { Remove-Item "env:$($_.Name)" }
  }
}
```

### 7.2 跑两种配置

```powershell
# 全 NPU（编码器也在 NPU）
& $sweep tbl_npu
# 编码器在 CPU，LLM 在 NPU
& $sweep tbl_cpu -CpuEncoder
```

- 两条命令依次执行，不要同时跑，因为都占用 8080 端口和 NPU。
- 每条命令包含模型编译，耗时约 15–20 分钟。
- 想看每个模型的编译耗时：在 `$a` 后面追加 ` -lv 4`，然后在 `.log` 中搜索 `model of KV window`。

产物：

| 文件 | 内容 |
|---|---|
| `qwen3vl_sweep\tbl_npu.csv` / `tbl_cpu.csv` | 每个请求一行 |
| `qwen3vl_sweep\tbl_npu.log` / `tbl_cpu.log` | server 日志（stderr） |

CSV 列与表格列的对应：

| 表格列 | CSV 列 | 来源 |
|---|---|---|
| prompt token | `prompt_n` | `timings.prompt_n`（不含复用缓存的 `cache_n` 3–4 个 token） |
| prefill 耗时 | `prompt_s` | `timings.prompt_ms / 1000`，包含请求中触发的编码器和 LLM 编译 |
| decode t/s | `decode_tps` | `timings.predicted_per_second`（128 token，temperature 0） |

查看结果：

```powershell
Import-Csv qwen3vl_sweep\tbl_npu.csv | Format-Table req,prompt_n,prompt_s,decode_tps,answer -AutoSize
Import-Csv qwen3vl_sweep\tbl_cpu.csv | Format-Table req,prompt_n,prompt_s,decode_tps,answer -AutoSize
```

所有回答都应识别出黄色拉布拉多。

## 8. 读表注意

- **请求顺序会影响 prefill 耗时。** 没有使用模型缓存，编译结果只保存在当前进程里：
  - 第一个图片请求（128 px）要编译图片图的 256 窗口 prefill 模型和 5 个 decode 模型（约 140 s）。
  - 256 / 512 px 直接复用这些模型。
  - 768 px 的 KV 超过 256 行，图片图和文本图各要编一个 512 窗口的 prefill 模型（各约 93 s）。
  - 全 NPU 时，每换一种图片尺寸，编码器都要按新输入形状重新编译：128 px 12 s，256 px 18 s，512 px 60 s，768 px 179 s。
- **纯文本只需 0.5 s。** 文本图的模型在启动预热时已经编好。
- **想看纯推理耗时**，可以对同一尺寸连续发两次请求，以第二次为准；或者设置 `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` 来复用编译结果。
- **偶发崩溃：** 曾出现一次 NPU 驱动在 256 px prefill 时崩溃（`npu_level_zero_umd.dll`，0xc0000005），重跑后正常。
