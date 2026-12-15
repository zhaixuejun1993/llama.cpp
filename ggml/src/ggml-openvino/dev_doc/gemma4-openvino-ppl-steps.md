# Windows 复现步骤：OpenVINO NPU + llama.cpp + Lenovo Gemma 4 E2B PPL

目标：使用同一个 Lenovo Gemma 4 E2B GGUF 和 WikiText-2 raw test，在 Intel NPU 上复现 FP32、FP16、INT8（Q8_0）三组 20-chunk PPL 对照。从有 `openvino/` 和 `llama.cpp/` 两个 Git 仓库的工作区根目录，在**同一个 x64 Developer PowerShell（PowerShell 5.1）** 中按顺序执行。所有构建和测试命令都直接列出，无需本地 PowerShell 脚本。实验使用独立 Git 工作树和构建目录，不更改当前分支或正常 server 的 DLL。不需要 OpenVINO GenAI 或 `llama-server`。

## 1. 准备工具和 OpenVINO Runtime

- Windows x64、带 Intel AI Boost NPU 的机器，以及 Windows 能识别的 Intel NPU 驱动。参考数据来自 NPU 5010、OpenVINO 2026.5.1。
- Visual Studio 2022 或 Build Tools（**使用 C++ 的桌面开发**、x64 MSVC 工具集和 Windows SDK），以及 Git、CMake、Ninja。用 Visual Studio 的 Developer PowerShell 并选择 x64；如果使用普通 PowerShell，可以从下方第一段命令导入 MSVC 环境。不要用 `pip install openvino` 代替 C++ Runtime 安装。
- 下面使用本地 Git 仓库中的历史提交；如提交不在本地，先从含有该提交的 fork 获取。OpenVINO 的版本号相同不代表构建相同；为接近参考环境，优先使用记录的源码提交和驱动。

### 1.1 初始化工具链和实验目录

```powershell
$ErrorActionPreference = 'Stop'
if ($env:VSCMD_ARG_TGT_ARCH -ne 'x64') {
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vs = & $vswhere -latest -products '*' -version '[17.0,18.0)' `
        -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
    if (!$vs) { throw 'Visual Studio 2022 C++ toolset not found' }
    Import-Module (Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
}
Get-Command cl,cmake,ninja,git

function Invoke-Checked([scriptblock]$Command) {
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue' # PS 5.1 may report native stderr as non-terminating errors.
    try { & $Command; $code = $LASTEXITCODE }
    finally { $ErrorActionPreference = $previous }
    if ($code -ne 0) { throw "Command failed ($code): $Command" }
}

$root = (Get-Location).Path
$lab = Join-Path $root 'gemma4-ppl-repro'
if (Test-Path -LiteralPath $lab) { throw "Experiment directory already exists: $lab" }
New-Item -ItemType Directory -Path $lab | Out-Null
```

### 1.2 配置、编译、安装 OpenVINO

在独立工作树中使用参考 Runtime 枚举日志记录的 OpenVINO 提交 `5c3c6b6882b`（2026.5.1）。启用 CPU、GPU、NPU 和 C++ 示例；保留 GPU 构建是为了生成 llama.cpp 所用的 OpenCL 导入库。此流程不构建 Python 绑定或 wheel。

```powershell
$ovSource = Join-Path $lab 'openvino'
$ovBuild = Join-Path $lab 'openvino-build'
$ovInstall = Join-Path $lab 'ov-install-dir'
Invoke-Checked { git -C openvino worktree add --detach $ovSource 5c3c6b6882b58601568f538fad48db39a13840ec }
Invoke-Checked { git -C $ovSource submodule update --init --recursive }
Invoke-Checked {
    cmake -S $ovSource -B $ovBuild -G 'Visual Studio 17 2022' -A x64 `
        "-DCMAKE_INSTALL_PREFIX=$ovInstall" -DENABLE_INTEL_CPU=ON -DENABLE_INTEL_GPU=ON `
        -DENABLE_INTEL_NPU=ON -DENABLE_SAMPLES=ON -DENABLE_PYTHON=OFF -DENABLE_WHEEL=OFF
}
Invoke-Checked { cmake --build $ovBuild --config Release --parallel }
Invoke-Checked { cmake --install $ovBuild --config Release --prefix $ovInstall }
```

若已有匹配的 C++ Release 安装和对应源码构建产物，可跳过 **1.2**，改用 `$ovSource = Join-Path $root 'openvino'` 和 `$ovInstall = Join-Path $root 'ov-install-dir'`。不要混用不同构建的头文件、CMake 包和 DLL。

### 1.3 使用安装后的 Runtime 验证 NPU

```powershell
$ovCmake = Join-Path $ovInstall 'runtime\cmake'
$ovBin = Join-Path $ovInstall 'runtime\bin\intel64\Release'
$tbbBin = Join-Path $ovInstall 'runtime\3rdparty\tbb\bin'
$tbbCmake = Join-Path $ovInstall 'runtime\3rdparty\tbb\lib\cmake\TBB'
$env:PATH = "$ovBin;$tbbBin;$env:PATH"
$samples = Join-Path $ovInstall 'samples\cpp'
$sampleBuild = Join-Path $lab 'verify-samples'
Invoke-Checked {
    cmake -S $samples -B $sampleBuild -G 'Visual Studio 17 2022' -A x64 `
        "-DOpenVINO_DIR=$ovCmake" "-DTBB_DIR=$tbbCmake" -DCMAKE_DISABLE_FIND_PACKAGE_PkgConfig=ON
}
Invoke-Checked { cmake --build $sampleBuild --config Release --target hello_query_device --parallel }
$query = Get-ChildItem -LiteralPath $sampleBuild -Recurse -File -Filter 'hello_query_device.exe' |
    Select-Object -First 1
if (!$query) { throw 'hello_query_device.exe missing' }
Invoke-Checked { & $query.FullName } | Tee-Object -FilePath (Join-Path $lab 'hello_query_device.log')
```

确认 `Available devices` 下列出 `CPU` 和 `NPU`（或 `NPU.0`）再继续。若缺 NPU，先检查设备管理器和 Windows NPU 驱动。CMake 找不到 OpenVINO 时，确认 `runtime/cmake/OpenVINOConfig.cmake` 来自 **install** 输出，而不是源码目录。

## 2. 从历史提交恢复实验后端，并单独编译

普通的 `xuejun/lenovo-gemma4-support` 不等同于实验版。使用与本文同目录的 [归档补丁](./gemma4-requant-experiment-8256cf4a8.patch)，只把它应用到当时的基准提交，不直接修改当前分支。补丁是实验源码，不是构建脚本。

```powershell
$base = '8256cf4a83856aa1a407294fd3469b332ecc6d81'
$patch = (Resolve-Path (Join-Path $root 'llama.cpp\ggml\src\ggml-openvino\dev_doc\gemma4-requant-experiment-8256cf4a8.patch')).Path
$source = Join-Path $lab 'llama.cpp'
Invoke-Checked { git -C llama.cpp worktree add --detach $source $base }
Invoke-Checked { git -C $source apply --check $patch }
Invoke-Checked { git -C $source apply $patch }
```

准备 OpenCL C 与 C++ 头文件（同一个 include 根）。复用已有的 OpenCL SDK；若缺少头文件，可从 Khronos 官方仓库取同一版本的两套头文件：

```powershell
$clInclude = Join-Path $root 'opencl-sdk\include'
if (!(Test-Path "$clInclude\CL\cl.h") -or !(Test-Path "$clInclude\CL\cl2.hpp")) {
    $clC = Join-Path $lab 'OpenCL-Headers'
    $clCpp = Join-Path $lab 'OpenCL-CLHPP'
    Invoke-Checked { git clone --depth 1 --branch v2024.10.24 https://github.com/KhronosGroup/OpenCL-Headers.git $clC }
    Invoke-Checked { git clone --depth 1 --branch v2024.10.24 https://github.com/KhronosGroup/OpenCL-CLHPP.git $clCpp }
    $clInclude = Join-Path $lab 'opencl-include'
    New-Item -ItemType Directory -Path "$clInclude\CL" -Force | Out-Null
    Copy-Item "$clC\CL\*", "$clCpp\include\CL\*" "$clInclude\CL"
}
$ovSourceBin = Join-Path $ovSource 'bin\intel64\Release'
$clLib = Join-Path $ovSourceBin 'OpenCL.lib'
if (!(Test-Path -LiteralPath $clLib -PathType Leaf)) {
    throw "OpenCL import library missing: $clLib. Check the Release GPU build from step 1.2."
}

# Ninja 使用当前会话的 x64 MSVC；不要给 Ninja 传 -A x64。
$build = Join-Path $source 'build'
Invoke-Checked {
    cmake -S $source -B $build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_OPENVINO=ON `
        -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF `
        "-DOpenVINO_DIR=$ovCmake" "-DTBB_DIR=$tbbCmake" `
        "-DOpenCL_INCLUDE_DIR=$clInclude" "-DOpenCL_LIBRARY=$clLib"
}
Invoke-Checked { cmake --build $build --config Release --parallel --target ggml-openvino llama-perplexity }
$bin = Join-Path $build 'bin'
$exe = Join-Path $bin 'llama-perplexity.exe'
$env:PATH = "$bin;$ovBin;$tbbBin;$ovSourceBin;$env:PATH"
foreach ($name in 'llama-perplexity.exe', 'llama-perplexity-impl.dll', 'ggml-openvino.dll') {
    if (!(Test-Path -LiteralPath (Join-Path $bin $name) -PathType Leaf)) { throw "Build output missing: $name" }
}
Invoke-Checked { & $exe --version }
```

`--version` 只检查程序和 DLL 是否能加载；第 4 节才验证 NPU 推理。若想更换生成器或 Runtime，使用新的构建目录，不要复用不匹配的 CMake cache。

## 3. 准备模型和 WikiText-2 数据

准备 **原始 Lenovo Gemma 4 E2B GGUF**，不要用别的 Gemma 4 E2B 量化文件，也不要预先修改 GGUF。WikiText-2 使用 raw 版的 `wiki.test.raw`，不是训练集或 tokenized 版。已有输入可直接引用，不必复制模型。

```powershell
$model = Join-Path $root '0-new-native-genai-files\models\Lenovo-Gemma-4-E2B.gguf'
$data = Join-Path $root 'bench-cache\wikitext-2-raw\wikitext-2-raw\wiki.test.raw'
if (!(Test-Path -LiteralPath $model -PathType Leaf)) { throw "Missing Lenovo GGUF: $model" }
if (!(Test-Path -LiteralPath $data -PathType Leaf)) {
    $zip = Join-Path $lab 'wikitext-2-raw-v1.zip'
    $extract = Join-Path $lab 'wikitext2-extract'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip' -OutFile $zip
    Expand-Archive -LiteralPath $zip -DestinationPath $extract
    $raw = @(Get-ChildItem -LiteralPath $extract -Recurse -File -Filter 'wiki.test.raw')
    if ($raw.Count -ne 1) { throw 'Expected exactly one wiki.test.raw in the archive' }
    $data = $raw[0].FullName
}

$expected = @{
    $model = 'D8769E2DA2D71A7DBDC4CF90C3F109C7D45F2F8D86EEC9905669CE22EC9AB67C'
    $data  = '173C87A53759E0201F33E0CCF978E510C2042D7F2CB78229D9A50D79B9E7DD08'
}
foreach ($path in $expected.Keys) {
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $expected[$path]) {
        throw "Input differs from the reference run: $path"
    }
}
```

## 4. 用 `llama-perplexity` 顺序运行三组矩阵

关闭其他 NPU 负载，包括正在运行的 `llama-server`。下面直接启动 `llama-perplexity.exe`，每种配置一个进程。使用专用 PowerShell 窗口，因为命令会清除继承的 `GGML_OPENVINO_*` 与 `LLAMA_ARG_*` 环境变量。

```powershell
$logs = Join-Path $lab 'bench-logs-gemma4-ppl'
$counts = [ordered]@{ q3_k = 2; q4_k = 105; q6_k = 65; q4_1 = 32; q8_0 = 74 }
$modes = @('cpu', 'all_q4_0', 'all_target') + @($counts.Keys)
function Invoke-PplMatrix([ValidateSet('f32','f16','int8')][string]$Precision,
                          [int]$Chunks = 20, [string[]]$Modes = $modes) {
    $target = @{ f32 = 'F32'; f16 = 'F16'; int8 = 'Q8_0' }[$Precision]
    $tag = @{ f32 = 'requant'; f16 = 'requant-f16'; int8 = 'requant-int8' }[$Precision]
    $outDir = Join-Path $logs "$tag-${Chunks}ch-$(Get-Date -Format yyyyMMdd-HHmmss-fff)"
    New-Item -ItemType Directory -Path $outDir | Out-Null
    Write-Host "Logs: $outDir"
    Get-FileHash -LiteralPath @($model, $data, $exe, "$bin\ggml-openvino.dll", "$bin\llama-perplexity-impl.dll") |
        Export-Csv -NoTypeInformation (Join-Path $outDir 'inputs.csv')

    foreach ($mode in $Modes) {
        Get-ChildItem Env: | Where-Object Name -Match '^(GGML_OPENVINO_|LLAMA_ARG_)' | Remove-Item
        $argsForRun = @('-m', "`"$model`"", '-f', "`"$data`"", '-c', '512', '-b', '512', '-ub', '512',
            '-fa', '1', '--chunks', "$Chunks", '-fit', 'off', '--no-warmup', '-lv', '4')
        $rowMode = $mode
        if ($mode -eq 'cpu') {
            $argsForRun += @('-dev', 'none', '-ngl', '0')
        } else {
            $argsForRun += @('-ngl', '999')
            $env:GGML_OPENVINO_DEVICE = 'NPU'
            $env:GGML_OPENVINO_PREFILL_CHUNK_SIZE = '512'
            $env:GGML_OPENVINO_NPU_HOST_GATHER = '0'
            $env:GGML_OPENVINO_KV_ONLY_PREFILL = '0'
            $env:GGML_OPENVINO_ENABLE_FALLBACK = '0'
            $env:GGML_OPENVINO_REDUCE_COMPILE_MEM = '1'
            $env:GGML_OPENVINO_COMPILATION_NUM_THREADS = '2'
            $env:GGML_OPENVINO_NPU_COMPILER_TYPE = 'PLUGIN'
            $env:GGML_OPENVINO_NPU_L0_HOST_TENSORS = '0'
            $env:GGML_OPENVINO_NPU_CONFIG = 'NPU_COMPILER_DYNAMIC_QUANTIZATION=NO,NPUW_DQ=NO,NPUW_FUNCALL_ASYNC=NO'
            if ($Precision -eq 'f32') { $env:GGML_OPENVINO_NPU_EXPERIMENT_PAGE_F32_EMBEDDING = '1' }
            if ($Precision -eq 'f16') { $env:GGML_OPENVINO_NPU_EXPERIMENT_PAGE_F16_EMBEDDING = '1' }
            if ($mode -eq 'all_target') { $rowMode = "all_$Precision" }
            $env:GGML_OPENVINO_NPU_REQUANT_EXPERIMENT = if ($mode -in 'all_q4_0','all_target' -or $Precision -eq 'f32') {
                $rowMode
            } else { "${mode}_$Precision" }
        }

        $stdout = Join-Path $outDir "$rowMode.out.log"
        $stderr = Join-Path $outDir "$rowMode.err.log"
        Write-Host "Running $Precision / $rowMode"
        $process = Start-Process -FilePath $exe -ArgumentList $argsForRun -WorkingDirectory $outDir `
            -NoNewWindow -Wait -PassThru -RedirectStandardOutput $stdout -RedirectStandardError $stderr
        $text = [IO.File]::ReadAllText($stderr) + "`n" + [IO.File]::ReadAllText($stdout)
        $num = '[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?'
        $ppl = [regex]::Match($text, "Final\s+estimate:\s*PPL\s*=\s*($num)\s*\+/-\s*($num)")
        $series = [regex]::Matches($text, "\[(\d+)\]$num,")
        $ids = ($series | ForEach-Object { $_.Groups[1].Value }) -join ','
        $calls = [regex]::Matches($text, 'requant experiment evaluated 256 outputs on NPU(?:\.\d+)?\b').Count
        $expectedCalls = if ($mode -eq 'cpu') { 0 } else { $Chunks }
        if ($process.ExitCode -ne 0 -or !$ppl.Success -or $ids -ne ((1..$Chunks) -join ',') -or
            $calls -ne $expectedCalls -or $text -match '\bZE_RESULT_ERROR_') {
            throw "PPL or device verification failed: $stderr"
        }
        if ($mode -ne 'cpu') {
            if ($text -notmatch 'offloaded (\d+)/\1 layers') { throw "Incomplete offload: $stderr" }
            if ($Precision -ne 'int8' -and $mode -in 'all_target','q3_k' -and
                $text -notmatch "q3_k -> $target \(paged NPU Gather\): per_layer_token_embd\.weight") {
                throw "Expected paged embedding path: $stderr"
            }
            foreach ($group in $counts.Keys) {
                $to = if ($mode -in $group,'all_target') { $target } else { 'Q4_0' }
                $tensors = [regex]::Matches($text, "(?im)requant experiment $group -> $to(?: \(paged NPU Gather\))?:\s+([^\r\n]+)")
                $names = @($tensors | ForEach-Object { $_.Groups[1].Value.Trim() } | Sort-Object -Unique)
                if ($names.Count -ne $counts[$group]) { throw "Wrong $group -> $to conversion count: $stderr" }
            }
        }
        [pscustomobject]@{
            mode = $rowMode; status = 'ok'; ppl = $ppl.Groups[1].Value
            error = $ppl.Groups[2].Value; npu_calls = $calls
        } | Export-Csv -Append -NoTypeInformation (Join-Path $outDir 'summary.csv')
    }
}
```

逐条执行。遇到错误，查看对应日志并修复后再运行下一组：

```powershell
# 可选：各验证一个 CPU / NPU chunk（这些结果不会进入表格）。
Invoke-PplMatrix f32 -Chunks 1 -Modes cpu,all_q4_0

# 正式测试：每轮 8 种配置，每种 20 chunks。
Invoke-PplMatrix f32
Invoke-PplMatrix f16
Invoke-PplMatrix int8
```

每组八行：CPU 原始 GGUF、NPU 五类全转 Q4_0、NPU 五类全转目标格式，再逐类单独转目标格式（其余四类仍转 Q4_0）。五类为 Q3_K、Q4_K、Q6_K、Q4_1、Q8_0。已是 F32 的 263 个张量不参与转换；纯 INT8 组若命中原生 Q8_0，则直接保留该张量的字节和 scale。

每个正式配置共计 5,100 个打分位置。CPU 用 `-dev none -ngl 0`；NPU 用 `-ngl 999`，关闭 CPU fallback、blob 缓存和动态量化。FP32/FP16 必须保留各自的分页变量，以避免高精度 per-layer embedding 的大块分配；INT8 不使用分页。若编译拒绝 Q4_K→FP32 或出现 Level Zero 内存错误，先核对 `PLUGIN`、`NPU_L0_HOST_TENSORS=0`、`NPUW_FUNCALL_ASYNC=NO` 和分页设置，不要把失败行当成有效结果。

## 5. 验收并合并结果

实验目录下的 `bench-logs-gemma4-ppl/` 会生成三个带时间戳的目录：`requant-20ch-*`、`requant-f16-20ch-*`、`requant-int8-20ch-*`。每个目录包含逐行 stdout/stderr、输入哈希 `inputs.csv` 和有效结果 `summary.csv`。确认每组八行均为 `ok`，CPU 的 `npu_calls` 为 0，每个 NPU 配置为 20。`ok` 还要求 PPL 有限、chunk 连续、全部层已 offload 且转换数量匹配；退出码 0 本身不够。

以下脚本读取本次实验目录中各精度最新的 20-chunk 结果，按配置合并，不使用可选冒烟测试的数据：

```powershell
$logs = Join-Path $lab 'bench-logs-gemma4-ppl'
$matrix = @{}
foreach ($precision in 'FP32', 'FP16', 'INT8') {
    $pattern = @{ FP32 = 'requant-20ch-*'; FP16 = 'requant-f16-20ch-*'; INT8 = 'requant-int8-20ch-*' }[$precision]
    $run = Get-ChildItem -LiteralPath $logs -Directory -Filter $pattern |
        Sort-Object Name -Descending | Select-Object -First 1
    if (!$run) { throw "No 20-chunk result for $precision" }
    $rows = @(Import-Csv -LiteralPath (Join-Path $run.FullName 'summary.csv'))
    $invalid = @($rows | Where-Object {
        $_.status -ne 'ok' -or ($_.mode -eq 'cpu' -and $_.npu_calls -ne '0') -or
        ($_.mode -ne 'cpu' -and $_.npu_calls -ne '20')
    })
    if ($rows.Count -ne 8 -or $invalid.Count) { throw "Invalid matrix: $($run.FullName)" }
    $matrix[$precision] = @{}
    foreach ($row in $rows) {
        $key = $row.mode -replace '^all_(f32|f16|int8)$', 'all_target'
        $matrix[$precision][$key] = $row.ppl
    }
}
$table = foreach ($key in 'cpu','all_q4_0','all_target','q3_k','q4_k','q6_k','q4_1','q8_0') {
    foreach ($precision in 'FP32', 'FP16', 'INT8') {
        if (!$matrix[$precision].ContainsKey($key)) { throw "Missing $key in $precision" }
    }
    [pscustomobject]@{
        Mode = $key; FP32 = $matrix.FP32[$key]; FP16 = $matrix.FP16[$key]; INT8 = $matrix.INT8[$key]
    }
}
$table | Format-Table -AutoSize
```

## 参考结果：WikiText-2，20 chunks（PPL 越低越好）

| 配置 | FP32 | FP16 | INT8（Q8_0） |
|---|---:|---:|---:|
| CPU 原始 GGUF | 56.6899 | 56.6899 | 56.6899 |
| NPU 全 Q4_0 对照 | 72.0374 | 72.0216 | 72.0149 |
| 五类全部转目标格式 | 56.2725 | 56.4429 | **57.9382** |
| 仅 Q3_K | 72.3412 | 72.3603 | 72.4150 |
| 仅 Q4_K | 67.3288 | 67.3083 | 67.4352 |
| 仅 Q6_K | 59.9780 | 59.9855 | **58.1701** |
| 仅 Q4_1 | 73.0514 | 73.0634 | 74.4345 |
| 仅 Q8_0 | 66.4140 | 66.3588 | 75.5263 |

FP32、FP16 和 Q8_0 指的是权重表示，不是 NPU 端到端计算精度。参考三轮使用相同模型和数据，但 OpenVINO 后端 DLL 构建不同；复测时建议三组使用同一份实验构建。驱动、编译器和构建不同可能影响结果，不应要求逐位一致。

以下链接指向外层工作区中的参考资料，不在 llama.cpp 仓库内。原始结果：[FP32](../../../../../bench-logs-gemma4-ppl/requant-20ch-20261208-140249-926/summary.csv) · [FP16](../../../../../bench-logs-gemma4-ppl/requant-f16-20ch-20261209-060157-418/summary.csv) · [INT8](../../../../../bench-logs-gemma4-ppl/requant-int8-20ch-20261209-073508-230/summary.csv)。更多解释和故障排查见 [PPL 技能参考](../../../../../.github/skills/npu-perf-bench/references/gemma4-requant-ppl.md)。