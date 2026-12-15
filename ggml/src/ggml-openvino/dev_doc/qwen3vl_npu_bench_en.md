# Qwen3-VL 4B with llama-server on NPU: from build to benchmark table

Goal: build OpenVINO and llama.cpp (OpenVINO backend) from source, load the Qwen3-VL 4B vision model in llama-server, send images of different sizes, and get the table below (KV_SLICE=256 + NPU_DECODE_UNFOLD=1).

| Long edge (px) | Prompt tokens | Full NPU prefill time (incl. encoder compile) | Full NPU decode t/s | Encoder on CPU: prefill time | Encoder on CPU: decode t/s |
|---|---|---|---|---|---|
| Text only | 14 | 0.5 s | **23.97** | 0.5 s | **23.96** |
| 128 | 25 | 150.1 s | **23.80** | 139.2 s | **23.91** |
| 256 | 68 | 19.2 s | **23.97** | 2.0 s | 21.54 |
| 512 | 220 | 60.9 s | **23.03** | 4.5 s | **22.51** |
| 768 | 492 | 363.8 s | 21.37 | 195.5 s | 21.32 |

All paths are relative to the workspace root `xuejun-dev\`. All commands run in Windows PowerShell 5.1.

---

## 0. Environment and versions

| Item | Value |
|---|---|
| OS | Windows, Intel NPU (driver `npu_level_zero_umd.dll` 32.0.201.14231) |
| Build tools | VS 2022 (with the x64 C++ toolset), `cmake`, `ninja`, `git`, all in PATH |
| Python | 3.14, using `.venv-genai` (needs `pillow` to resize images) |
| OpenVINO | `openvino/`, branch `xuejun/fix-npuw-issue` (`f5f4e11a`), remote github.com/zhaixuejun1993/openvino |
| llama.cpp | `llama.cpp/`, branch `xuejun/lenovo-gemma4-support` (`2ff91babb`), remote github.com/zhaixuejun1993/llama.cpp |
| OpenCL | Headers in `opencl-sdk\include\CL\` (see 3.1). Import library `openvino\bin\intel64\Release\OpenCL.lib` comes from step 2 |

llama.cpp must contain these three commits:

- `f59c408a1` ggml-openvino: support qwen3-vl vision on NPU
- `9c8c49458` ggml-openvino: recompile the NPU encoder when its input shape changes. Without it, changing the image size fails.
- `2ff91babb` ggml-openvino: pick the NPU decode KV window from the KV rows written. Without it, a 768 px image with kv256 stops after 2–4 output tokens.

## 1. Get the sources

```powershell
cd C:\Users\Administrator\Desktop\xuejun-dev
git clone -b xuejun/fix-npuw-issue https://github.com/zhaixuejun1993/openvino.git openvino
git -C openvino submodule update --init --recursive
git clone -b xuejun/lenovo-gemma4-support https://github.com/zhaixuejun1993/llama.cpp.git llama.cpp
git -C llama.cpp log --oneline -3    # the top three should be 2ff91babb / 9c8c49458 / f59c408a1
```

## 2. Build and install OpenVINO

### 2.1 Set pip constraints

The OpenVINO build also builds a Python wheel, so set up pip first:

- By default pip pulls setuptools ≥ 82.
- When dependencies conflict, pip prints "ERROR: dependency resolver", and MSBuild treats that line as a build error.

```powershell
cd C:\Users\Administrator\Desktop\xuejun-dev
$ws = $PWD.Path
$env:PIP_NO_WARN_CONFLICTS = "1"
$c = Join-Path $env:TEMP "ov_wheel_pip_constraint.txt"
Set-Content -Path $c -Value "setuptools<82" -Encoding ASCII
$env:PIP_CONSTRAINT = $c
$env:PIP_BUILD_CONSTRAINT = $c
```

### 2.2 Configure, build, install

Use the Visual Studio 2022 generator (x64) and enable the CPU/GPU/NPU plugins and the samples:

```powershell
cmake -G "Visual Studio 17 2022" -A x64 -S openvino -B openvino-build `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_INSTALL_PREFIX="$ws\ov-install-dir" `
  -DENABLE_INTEL_CPU=ON -DENABLE_INTEL_GPU=ON -DENABLE_INTEL_NPU=ON `
  -DENABLE_SAMPLES=ON
cmake --build openvino-build --config Release --parallel $env:NUMBER_OF_PROCESSORS
cmake --install openvino-build --config Release --prefix "$ws\ov-install-dir"
```

- `-G` only takes effect on the first configure. To switch generators, delete `openvino-build\CMakeCache.txt` first.
- Build outputs go to `openvino\bin\intel64\Release\`. The `OpenCL.lib` there is used in step 3.
- After install, these must exist:
  - `ov-install-dir\runtime\cmake\OpenVINOConfig.cmake`
  - `ov-install-dir\runtime\bin\intel64\Release\`
  - `ov-install-dir\samples\cpp\CMakeLists.txt`

### 2.3 Check devices with hello_query_device

Build the sample against the install directory and run it:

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

The output must list `CPU`, `GPU` (or `GPU.0`) and `NPU`. If `NPU` is missing, check the NPU driver and do not continue.

## 3. Build llama.cpp (OpenVINO backend)

### 3.1 Prepare the OpenCL headers

`cl.h` and `cl2.hpp` must be under the same include root. Copy them from the OpenVINO source tree:

```powershell
New-Item -ItemType Directory -Force opencl-sdk\include\CL | Out-Null
Copy-Item openvino\thirdparty\ocl\cl_headers\CL\* opencl-sdk\include\CL\ -Recurse -Force
Copy-Item openvino\thirdparty\ocl\clhpp_headers\include\CL\* opencl-sdk\include\CL\ -Force
Test-Path opencl-sdk\include\CL\cl.h, opencl-sdk\include\CL\cl2.hpp, openvino\bin\intel64\Release\OpenCL.lib   # all should be True
```

### 3.2 Load the MSVC environment

This step uses Ninja, which needs `cl.exe` in PATH. Import the environment variables from `vcvars64.bat` into the current PowerShell:

```powershell
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * `
  -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && set" | ForEach-Object {
  if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "Env:$($Matches[1])" -Value $Matches[2] }
}
Get-Command cmake, ninja, cl | Select-Object Name, Source   # all three must be found
```

### 3.3 Configure and build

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

- Outputs go to `llama.cpp\build\bin\`, mainly `llama-server.exe`, `llama-simple.exe` and `ggml-openvino.dll`.
- If you later change only `llama.cpp\ggml\src\ggml-openvino`, rerun just the last `cmake --build` (incremental build).

### 3.4 Set the runtime PATH

You need the same PATH later to run llama-server:

```powershell
$env:PATH = "$ws\llama.cpp\build\bin;$ws\ov-install-dir\runtime\bin\intel64\Release;$ws\ov-install-dir\runtime\3rdparty\tbb\bin;$ws\openvino\bin\intel64\Release;$env:PATH"
```

### 3.5 Check that the backend really runs on NPU

If the device is not available, the backend **silently falls back to CPU**, so always check the log:

```powershell
Get-ChildItem env: | Where-Object Name -like 'GGML_OPENVINO_*' | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:GGML_OPENVINO_DEVICE = "NPU"
llama.cpp\build\bin\llama-simple.exe -m 0-new-native-genai-files\models\unsloth-qwen3vl\Qwen3-VL-4B-Instruct-Q4_K_M.gguf -n 20 "Who are you?" 2> llama_simple_verify.err.txt
Select-String -Path llama_simple_verify.err.txt -Pattern 'OpenVINO: using device|decoded \d+ tokens'
Remove-Item env:GGML_OPENVINO_DEVICE
```

The output must contain both lines:

- `OpenVINO: using device NPU`
- `decoded N tokens` (N > 0)

This step uses the model from section 4. You can run it after the model is downloaded.

## 4. Download the model

Put these two files in `0-new-native-genai-files\models\unsloth-qwen3vl\` (from the Hugging Face repo `unsloth/Qwen3-VL-4B-Instruct-GGUF`):

| File | Size | Role |
|---|---|---|
| `Qwen3-VL-4B-Instruct-Q4_K_M.gguf` | 2,497,282,336 B | Language model (LLM) |
| `mmproj-F16.gguf` | 836,180,640 B | Vision encoder |

```powershell
.venv-genai\Scripts\huggingface-cli.exe download unsloth/Qwen3-VL-4B-Instruct-GGUF Qwen3-VL-4B-Instruct-Q4_K_M.gguf mmproj-F16.gguf --local-dir 0-new-native-genai-files\models\unsloth-qwen3vl
```

## 5. Prepare image requests of different sizes

Prepare a source image `dog.jpg` (here a 700×577 photo of a yellow Labrador). The command below:

1. Scales it so the long edge is 128/256/512/768 px, keeping the aspect ratio (BICUBIC, saved as JPEG quality 95).
2. Base64-encodes each image.
3. Writes an OpenAI-format request `qwen3vl_sweep\req_<long edge>.json`.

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

Expected output: `req_128.json (128, 106)`, `req_256.json (256, 211)`, `req_512.json (512, 422)`, `req_768.json (768, 633)`.

## 6. Start llama-server by hand (optional, to see how it works)

This setup matches "llama-server Qwen3-VL 4B vision (OpenVINO NPU, no cache)" in `.vscode\launch.json`:

```powershell
Get-ChildItem env: | Where-Object Name -like 'GGML_OPENVINO_*' | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:GGML_OPENVINO_DEVICE = "NPU"
$env:GGML_OPENVINO_PREFILL_CHUNK_SIZE = "512"
$env:GGML_OPENVINO_NPU_HOST_GATHER = "1"
$env:GGML_OPENVINO_NPU_TOKEN_EMBD_QUANT = "q8_0_c"
$env:GGML_OPENVINO_LAZY_HOST_THRESHOLD_MB = "128"
$env:GGML_OPENVINO_REDUCE_COMPILE_MEM = "1"
$env:GGML_OPENVINO_KV_ONLY_PREFILL = "1"
$env:GGML_OPENVINO_KV_SLICE = "256"            # decode KV windows 256/512/1024/2048/4096
$env:GGML_OPENVINO_NPU_DECODE_UNFOLD = "1"     # one infer request per layer in decode, ~18.5 -> 24 t/s

$m = "0-new-native-genai-files\models\unsloth-qwen3vl"
llama.cpp\build\bin\llama-server.exe -m "$m\Qwen3-VL-4B-Instruct-Q4_K_M.gguf" --mmproj "$m\mmproj-F16.gguf" `
  -c 4096 -np 1 -b 3072 -ub 1024 -fa 1 --ctx-checkpoints 0 --cache-ram 0 --reasoning off --port 8080
# Encoder on CPU: append --no-mmproj-offload
# Per-model compile times: append -lv 4 and search the log for "model of KV window"
```

- At startup, the warmup compiles the text graph's 5 decode models and its 256-window prefill model. This takes about 140–150 s. Wait until `/health` returns `ok` before sending requests.
- Send a request from another terminal and read the `timings` in the response:

```powershell
$r = Invoke-RestMethod http://127.0.0.1:8080/v1/chat/completions -Method Post -ContentType 'application/json' -InFile qwen3vl_sweep\req_256.json -TimeoutSec 1800
$r.timings | Select-Object prompt_n, cache_n, prompt_ms, predicted_n, predicted_per_second
$r.choices[0].message.content
```

## 7. Produce the table

### 7.1 Define the test run

Each run of `$sweep` below does the following:

1. Clears all `GGML_OPENVINO_*` variables and sets them again as in section 6.
2. Starts llama-server in the background.
3. Waits until `/health` returns `ok` (the startup warmup compile takes about 140–150 s).
4. In the **same server process**, sends these requests in order: text only → 128 → 256 → 512 → 768 px image.
5. Records each request's `timings`, stops the server, and writes the results to a CSV.

First run this in the current PowerShell:

```powershell
$ws = "C:\Users\Administrator\Desktop\xuejun-dev"
cd $ws
$env:PATH = "$ws\llama.cpp\build\bin;$ws\ov-install-dir\runtime\bin\intel64\Release;$ws\ov-install-dir\runtime\3rdparty\tbb\bin;$ws\openvino\bin\intel64\Release;$env:PATH"

$sweep = {
  param([string]$Out, [switch]$CpuEncoder)
  # 1. Environment variables (same as section 6)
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

  # 2. Start llama-server in the background (add --no-mmproj-offload for the CPU encoder)
  $m = "$ws\0-new-native-genai-files\models\unsloth-qwen3vl"
  $a = "-m `"$m\Qwen3-VL-4B-Instruct-Q4_K_M.gguf`" --mmproj `"$m\mmproj-F16.gguf`" -c 4096 -np 1 -b 3072 -ub 1024 -fa 1 --ctx-checkpoints 0 --cache-ram 0 --reasoning off --port 8080"
  if ($CpuEncoder) { $a += " --no-mmproj-offload" }
  $p = Start-Process "$ws\llama.cpp\build\bin\llama-server.exe" -ArgumentList $a -PassThru -WindowStyle Hidden `
         -RedirectStandardError "$ws\qwen3vl_sweep\$Out.log" -RedirectStandardOutput "$ws\qwen3vl_sweep\$Out.log.out"
  try {
    # 3. Wait until ready (up to ~10 minutes)
    $ok = $false
    for ($i = 0; $i -lt 300 -and -not $p.HasExited; $i++) {
      try { if ((Invoke-RestMethod http://127.0.0.1:8080/health -TimeoutSec 2).status -eq 'ok') { $ok = $true; break } } catch {}
      Start-Sleep 2
    }
    if (-not $ok) { throw "llama-server not ready, see qwen3vl_sweep\$Out.log" }

    # 4. Text only + each image size, in order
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
    # 5. Save the results
    $rows | Export-Csv "$ws\qwen3vl_sweep\$Out.csv" -NoTypeInformation
    $rows | Format-Table -AutoSize | Out-String -Width 200
  } finally {
    Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
    Get-ChildItem env: | Where-Object Name -like 'GGML_OPENVINO_*' | ForEach-Object { Remove-Item "env:$($_.Name)" }
  }
}
```

### 7.2 Run both configurations

```powershell
# Full NPU (encoder also on NPU)
& $sweep tbl_npu
# Encoder on CPU, LLM on NPU
& $sweep tbl_cpu -CpuEncoder
```

- Run the two commands one after the other, not at the same time: both use port 8080 and the NPU.
- Each run includes model compilation and takes about 15–20 minutes.
- To see each model's compile time, append ` -lv 4` to `$a`, then search the `.log` for `model of KV window`.

Outputs:

| File | Content |
|---|---|
| `qwen3vl_sweep\tbl_npu.csv` / `tbl_cpu.csv` | One row per request |
| `qwen3vl_sweep\tbl_npu.log` / `tbl_cpu.log` | Server log (stderr) |

How the CSV columns map to the table columns:

| Table column | CSV column | Source |
|---|---|---|
| Prompt tokens | `prompt_n` | `timings.prompt_n` (excludes the 3–4 reused cached tokens in `cache_n`) |
| Prefill time | `prompt_s` | `timings.prompt_ms / 1000`; includes any encoder and LLM compiles triggered by the request |
| Decode t/s | `decode_tps` | `timings.predicted_per_second` (128 tokens, temperature 0) |

View the results:

```powershell
Import-Csv qwen3vl_sweep\tbl_npu.csv | Format-Table req,prompt_n,prompt_s,decode_tps,answer -AutoSize
Import-Csv qwen3vl_sweep\tbl_cpu.csv | Format-Table req,prompt_n,prompt_s,decode_tps,answer -AutoSize
```

Every answer should identify a yellow Labrador.

## 8. Notes on reading the table

- **Request order affects prefill time.** No model cache is used, so compiled models live only in the current process:
  - The first image request (128 px) compiles the image graph's 256-window prefill model and 5 decode models (about 140 s).
  - 256 and 512 px reuse these models.
  - At 768 px the KV exceeds 256 rows, so the image graph and the text graph each compile a 512-window prefill model (about 93 s each).
  - With full NPU, the encoder is recompiled for each new image size, because its input shape changes: 128 px 12 s, 256 px 18 s, 512 px 60 s, 768 px 179 s.
- **Text only takes 0.5 s.** The text graph's models were already compiled during the startup warmup.
- **To see pure inference time**, send the same size twice in a row and use the second result, or set `GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR` to reuse compiled models.
- **Sporadic crash:** once, the NPU driver crashed during the 256 px prefill (`npu_level_zero_umd.dll`, 0xc0000005). A rerun passed.
