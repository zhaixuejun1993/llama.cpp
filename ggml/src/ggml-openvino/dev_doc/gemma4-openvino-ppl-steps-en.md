# Reproducing Lenovo Gemma 4 E2B perplexity on Windows with OpenVINO NPU and llama.cpp

[简体中文](./gemma4-openvino-ppl-steps.md)

Reproduce three 20-chunk perplexity (PPL) comparisons for FP32, FP16, and INT8 (Q8_0) using the same Lenovo Gemma 4 E2B GGUF and WikiText-2 raw test split on an Intel NPU. Start from the workspace root containing both the `openvino/` and `llama.cpp/` Git repositories, and run the steps in order in the **same x64 Developer PowerShell (Windows PowerShell 5.1) session**. All build and test commands are shown inline; no local helper scripts are required. Separate Git worktrees and build directories keep your current branch and normal server DLLs unchanged. You do not need OpenVINO GenAI or `llama-server`.

## 1. Set up the tools and OpenVINO Runtime

- Windows x64, an Intel AI Boost NPU, and an Intel NPU driver recognized by Windows. The reference runs used an NPU 5010 and OpenVINO 2026.5.1.
- Visual Studio 2022 or Build Tools with **Desktop development with C++**, the x64 MSVC toolset, and the Windows SDK, plus Git, CMake, and Ninja. Use Visual Studio Developer PowerShell with the x64 toolchain, or initialize it from ordinary PowerShell with the first block below. Do not substitute `pip install openvino` for the C++ Runtime installation.
- The commands use historical commits in the local repositories. If a commit is missing, fetch it from a fork that contains it. Matching OpenVINO version numbers do not guarantee identical builds; prefer the recorded source commit and a matching driver when available.

### 1.1 Initialize the toolchain and experiment directory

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

### 1.2 Configure, build, and install OpenVINO

Use the OpenVINO commit `5c3c6b6882b` (2026.5.1), recorded in the reference device enumeration log, in a separate worktree. Enable the CPU, GPU, and NPU plugins and the C++ samples. Keep the GPU plugin enabled to build the OpenCL import library used by llama.cpp. This workflow does not build Python bindings or a wheel.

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

If you already have a matching C++ Release installation and its source build artifacts, skip **1.2** and set `$ovSource = Join-Path $root 'openvino'` and `$ovInstall = Join-Path $root 'ov-install-dir'` instead. Do not mix headers, CMake packages, or DLLs from different builds.

### 1.3 Verify that the installed Runtime detects the NPU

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

Before proceeding, verify that `Available devices` lists both `CPU` and `NPU` (or `NPU.0`). If the NPU is missing, check Device Manager and the Windows NPU driver. If CMake cannot find OpenVINO, make sure `runtime/cmake/OpenVINOConfig.cmake` comes from the **installation**, not the source tree.

## 2. Restore and build the experimental backend separately

The regular `xuejun/lenovo-gemma4-support` branch does not enable these experiments. Use the [archived patch](./gemma4-requant-experiment-8256cf4a8.patch) next to this guide and apply it only to the recorded baseline commit in a separate worktree. The patch contains experimental source changes; it is not a build script.

```powershell
$base = '8256cf4a83856aa1a407294fd3469b332ecc6d81'
$patch = (Resolve-Path (Join-Path $root 'llama.cpp\ggml\src\ggml-openvino\dev_doc\gemma4-requant-experiment-8256cf4a8.patch')).Path
$source = Join-Path $lab 'llama.cpp'
Invoke-Checked { git -C llama.cpp worktree add --detach $source $base }
Invoke-Checked { git -C $source apply --check $patch }
Invoke-Checked { git -C $source apply $patch }
```

Put the OpenCL C and C++ headers under a common include root. Reuse an existing OpenCL SDK, or fetch matching header versions from the official Khronos repositories if the headers are missing:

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

# Ninja uses the current session's x64 MSVC toolchain; do not pass it -A x64.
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

`--version` checks only that the executable and DLLs can load. Section 4 verifies NPU inference. If you change the CMake generator or Runtime, use a fresh build directory rather than reusing an incompatible CMake cache.

## 3. Prepare the model and WikiText-2 data

Use the **original Lenovo Gemma 4 E2B GGUF**. Do not substitute a different Gemma 4 E2B quantization or modify the GGUF before testing. Use `wiki.test.raw` from the raw WikiText-2 distribution, not the training split or the tokenized dataset. You can point to existing inputs without copying the model.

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

## 4. Run all three matrices sequentially with `llama-perplexity`

Stop other NPU workloads, including any running `llama-server`. The commands below start `llama-perplexity.exe` directly, using a fresh process for each configuration. Use a dedicated PowerShell window: the commands clear inherited `GGML_OPENVINO_*` and `LLAMA_ARG_*` environment variables.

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

Run the commands one at a time. If a run fails, check its log and fix the error before starting the next matrix:

```powershell
# Optional: verify one chunk each on CPU and NPU (not included in the table).
Invoke-PplMatrix f32 -Chunks 1 -Modes cpu,all_q4_0

# Full runs: eight configurations per matrix, 20 chunks per configuration.
Invoke-PplMatrix f32
Invoke-PplMatrix f16
Invoke-PplMatrix int8
```

Each matrix has eight rows: the original GGUF on CPU, all five source types converted to Q4_0 on NPU, all five converted to the target format on NPU, and five rows that convert just one source type to the target while keeping the other four conversions at Q4_0. The source types are Q3_K, Q4_K, Q6_K, Q4_1, and Q8_0. The 263 tensors already in F32 are left unchanged. When the INT8 target applies to a native Q8_0 tensor, the original quantized bytes and scales are preserved.

Each full run scores 5,100 next-token positions. CPU uses `-dev none -ngl 0`; NPU uses `-ngl 999` with CPU fallback, blob caching, and dynamic quantization disabled. Keep the matching FP32 or FP16 paging variable enabled to avoid a large allocation for the per-layer token embedding. INT8 does not use paging. If compilation rejects Q4_K to FP32 or you see a Level Zero memory error, check the `PLUGIN` compiler, `NPU_L0_HOST_TENSORS=0`, `NPUW_FUNCALL_ASYNC=NO`, and the paging settings. Do not report failed rows as valid results.

## 5. Validate and merge the results

The `bench-logs-gemma4-ppl/` folder under the experiment directory contains three timestamped directories: `requant-20ch-*`, `requant-f16-20ch-*`, and `requant-int8-20ch-*`. Each contains stdout and stderr logs for each configuration, input hashes in `inputs.csv`, and valid results in `summary.csv`. Confirm that all eight rows per matrix are `ok`, with `npu_calls` equal to 0 for CPU and 20 for each NPU configuration. An `ok` row also requires a finite PPL, consecutive chunks, full layer offload on NPU, and the expected conversion counts. An exit code of 0 alone is not enough.

The commands below read the latest 20-chunk result for each precision and merge the results by configuration. The optional smoke test is excluded:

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

## Reference results: WikiText-2, 20 chunks (lower PPL is better)

| Configuration | FP32 | FP16 | INT8 (Q8_0) |
|---|---:|---:|---:|
| Original GGUF on CPU | 56.6899 | 56.6899 | 56.6899 |
| All-Q4_0 NPU control | 72.0374 | 72.0216 | 72.0149 |
| All five types to target format | 56.2725 | 56.4429 | **57.9382** |
| Q3_K only | 72.3412 | 72.3603 | 72.4150 |
| Q4_K only | 67.3288 | 67.3083 | 67.4352 |
| Q6_K only | 59.9780 | 59.9855 | **58.1701** |
| Q4_1 only | 73.0514 | 73.0634 | 74.4345 |
| Q8_0 only | 66.4140 | 66.3588 | 75.5263 |

FP32, FP16, and Q8_0 describe the weight representation, not the end-to-end NPU compute precision. The three reference matrices used the same model and data but different OpenVINO backend DLL builds. For reproduction, use a single experimental build across all three matrices. Driver, compiler, and build differences can affect PPL, so do not expect an exact match to the reference decimals.

The following links point to reference files in the outer workspace, not in the llama.cpp repository. Original results: [FP32](../../../../../bench-logs-gemma4-ppl/requant-20ch-20261208-140249-926/summary.csv) · [FP16](../../../../../bench-logs-gemma4-ppl/requant-f16-20ch-20261209-060157-418/summary.csv) · [INT8](../../../../../bench-logs-gemma4-ppl/requant-int8-20ch-20261209-073508-230/summary.csv). See the [PPL skill reference](../../../../../.github/skills/npu-perf-bench/references/gemma4-requant-ppl.md) for additional interpretation and troubleshooting.