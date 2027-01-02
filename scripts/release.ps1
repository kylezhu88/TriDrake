# Makes the package that people download: everything built from pinned sources in a folder of its own, tested, and packed as a ZIP file.
# usage: release.ps1 [-Version 0.1.0] [-Work out\release] [-Llama <git repository>] [-Newer <git repository or folder>] [-OpenClHeaders ..] [-OpenClLoader ..] [-Geniex <zip>] [-PdfJs <tgz>]
# Without the optional sources it downloads them (about 410 MB). GitHub Actions runs it too: .github/workflows/release.yml
# The tests in here use no model, NPU or GPU. `test.ps1 -Package <the ZIP file>` does, on a laptop that has them.
param([string]$Version = '', [string]$Work = '', [string]$Llama = 'https://github.com/ggml-org/llama.cpp', [string]$Newer = 'https://github.com/ggml-org/llama.cpp',
    [string]$OpenClHeaders = 'https://github.com/KhronosGroup/OpenCL-Headers', [string]$OpenClLoader = 'https://github.com/KhronosGroup/OpenCL-ICD-Loader', [string]$Geniex = '', [string]$PdfJs = '')
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
. "$root\tests\package\package.ps1"
if (-not $Work) { $Work = "$root\out\release" }
if (-not $Version) { $Version = ([regex]'TRIDRAKE_VERSION "([^"]+)"').Match((Get-Content "$root\CMakeLists.txt" -Raw)).Groups[1].Value }
$pinned = @{
    llama   = '56354d960f6da37d0de1d52f3cc5254b24298423' # our programs and GenieX's libraries share its data structures
    newer   = 'e251ff1fd3fb062bd2c7dda9d0c228039f1b06b8' # for the GPU library
    headers = 'a98488062f50c77c3e2edaf9c4f8dca7c41781ec'
    loader  = '18fdcd58286376124f938948aa8ed156079c1c16'
}
$geniexVersion = 'v0.14.0'
$geniexSum = '84566caa7a6290253cdd9f0d4873e897262578c3b8f9899fb70698d423541564'
$New = New-Item -ItemType Directory -Force $Work; $Work = $New.FullName

function Invoke-Tool([string]$what, [scriptblock]$command) {
    Write-Host "== $what"
    $before = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $command | Out-Host
    $ErrorActionPreference = $before
    if ($LASTEXITCODE) { throw "$what failed (exit $LASTEXITCODE)" }
}

# a source at a commit, with a patch if there is one
function Get-Source([string]$name, [string]$from, [string]$patch = '') {
    $to = "$Work\$name"
    if (Test-Path "$to\.ready") { return $to }
    if (Test-Path $to) { throw "$to is left from a run that failed. Delete it and start again" }
    if ((Test-Path $from) -and -not (Test-Path "$from\.git")) { # a folder with that source, for those without the commit in a repository
        Copy-Item -Recurse $from $to
        Invoke-Tool "copy $name" { git -C $to init -q }
    } else {
        Invoke-Tool "fetch $name" { git init -q $to; git -C $to config core.autocrlf false; git -C $to fetch -q --depth 1 $from $pinned[$name]; git -C $to checkout -q FETCH_HEAD }
    }
    if ($patch) { Invoke-Tool "patch $name" { git -C $to apply --whitespace=nowarn "$root\third_party\patches\$patch" } }
    New-Item "$to\.ready" -ItemType File | Out-Null
    $to
}

# ---- tools: Visual Studio with clang, CMake and Ninja
$vs = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -property installationPath
if (-not $vs) { throw 'Visual Studio not found' }
cmd /c "call `"$vs\VC\Auxiliary\Build\vcvarsall.bat`" arm64 >nul 2>nul && set" | ForEach-Object {
    if ($_ -match '^(PATH|INCLUDE|LIB|LIBPATH|WindowsSdk\w+|VCINSTALLDIR|VCToolsInstallDir|VCToolsRedistDir)=(.*)$') { Set-Item "Env:$($matches[1])" $matches[2] }
}
$cm = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake"
$env:PATH = (@("$vs\VC\Tools\Llvm\ARM64\bin", "$env:ProgramFiles\LLVM\bin", "$cm\CMake\bin", "$cm\Ninja") | Where-Object { Test-Path $_ }) -join ';' | ForEach-Object { "$_;$env:PATH" }
foreach ($t in 'clang-cl', 'cmake', 'ninja', 'git') { if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { throw "$t not found" } }
Invoke-Tool 'compiler' { clang-cl --version }

# ---- llama.cpp: the tokenizer, reading on the NPU with llama.cpp's own graph, and the import libraries of ggml
$source = Get-Source llama $Llama 'llama-tridrake.patch'
$built = "$source\build"
$same = '-G', 'Ninja Multi-Config', "-DCMAKE_TOOLCHAIN_FILE=$source\cmake\arm64-windows-llvm.cmake", '-DGGML_BACKEND_DL=ON', '-DGGML_HEXAGON=OFF', '-DLLAMA_BUILD_TESTS=OFF',
    '-DLLAMA_BUILD_EXAMPLES=OFF', '-DLLAMA_BUILD_SERVER=OFF', '-DLLAMA_BUILD_TOOLS=OFF', '-DLLAMA_CURL=OFF'
Invoke-Tool 'configure llama.cpp' { cmake -S $source -B $built @same -DGGML_OPENCL=OFF }
Invoke-Tool 'build llama.cpp' { cmake --build $built --config Release --target llama ggml-cpu }

# ---- the GPU library, from a newer llama.cpp
$headers = Get-Source headers $OpenClHeaders
$loader = Get-Source loader $OpenClLoader
Invoke-Tool 'configure OpenCL' { cmake -S $loader -B "$loader\build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl "-DOPENCL_ICD_LOADER_HEADERS_DIR=$headers" -DBUILD_TESTING=OFF }
Invoke-Tool 'build OpenCL' { cmake --build "$loader\build" --target OpenCL }
$opencl = Get-ChildItem "$loader\build" -Recurse -Filter OpenCL.lib | Select-Object -First 1
$source2 = Get-Source newer $Newer 'llama-gpu-long.patch'
Invoke-Tool 'patch the indexer' { git -C $source2 apply --whitespace=nowarn "$root\third_party\patches\llama-gpu-indexer.patch" }
Invoke-Tool 'patch Q4_0 keys and values' { git -C $source2 apply --whitespace=nowarn "$root\third_party\patches\llama-gpu-kv4.patch" }
$gpu = "$source2\build"
$same2 = $same | ForEach-Object { $_.Replace($source, $source2) }
Invoke-Tool 'configure the GPU library' { cmake -S $source2 -B $gpu @same2 -DGGML_NATIVE=OFF -DGGML_OPENCL=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=ON -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF -DGGML_OPENCL_ADRENO_BIN_KERNELS_FETCH=OFF -DGGML_OPENCL_EMBED_KERNELS=ON -DGGML_OPENCL_TARGET_VERSION=300 -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_MTMD=OFF "-DOpenCL_INCLUDE_DIR=$headers" "-DOpenCL_LIBRARY=$($opencl.FullName)" }
Invoke-Tool 'build the GPU library' { cmake --build $gpu --config Release --target ggml-opencl }

# ---- TriDrake
$mine = "$Work\tridrake"
$library = "$Work\pdfjs"
if (-not (Test-Path $library)) { & "$PSScriptRoot\get-pdfjs.ps1" -To $library -From $PdfJs | Out-Host }
Invoke-Tool 'configure TriDrake' { cmake -S $root -B $mine -G Ninja -DCMAKE_CXX_COMPILER=clang-cl -DCMAKE_BUILD_TYPE=Release "-DTRIDRAKE_LLAMA_SOURCE=$source" "-DTRIDRAKE_LLAMA_BUILD=$built" "-DTRIDRAKE_PDFJS=$library" "-DTRIDRAKE_VERSION=$Version" }
Invoke-Tool 'build TriDrake' { cmake --build $mine --target tridrake tridrake-tests }

# ---- GenieX's libraries for the NPU. Windows only runs NPU code with Microsoft's signature, so these cannot be built here.
if (-not $Geniex) {
    $Geniex = "$Work\geniex-$geniexVersion.zip"
    if (-not (Test-Path $Geniex)) { Invoke-Tool 'download GenieX' { curl.exe -sSfL -o $Geniex "https://github.com/qualcomm/GenieX/releases/download/$geniexVersion/geniex-bench-windows-arm64-$geniexVersion.zip" } }
}
if ((Get-FileHash $Geniex -Algorithm SHA256).Hash -ne $geniexSum) { throw "$Geniex is not the file it should be" }
$name = "tridrake-$Version-windows-arm64"
$package = "$Work\$name"
if (Test-Path $package) { throw "$package exists already. Delete it and start again" }
New-Item -ItemType Directory $package | Out-Null
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead((Resolve-Path $Geniex).Path)
try {
    foreach ($f in 'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll', 'ggml-hexagon.dll', 'libggml-htp-v81.so', 'libggml-htp.cat') {
        $e = @($zip.Entries | Where-Object { $_.FullName -match "/lib/llama_cpp/$([regex]::Escape($f))$" })
        if ($e.Count -ne 1) { throw "GenieX's package has no $f" }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($e[0], "$package\$f")
    }
} finally { $zip.Dispose() }
if ((Get-AuthenticodeSignature "$package\libggml-htp.cat").Status -ne 'Valid') { throw 'the signature of the NPU code is not valid' }

# ---- the package
Copy-Item "$mine\tridrake.exe", "$built\bin\Release\llama.dll", "$gpu\bin\Release\ggml-opencl.dll" $package
$runtime = Get-ChildItem "$env:VCToolsRedistDir\arm64" -Directory -Filter 'Microsoft.VC*.CRT' | Select-Object -First 1 # Microsoft allows to pass these files on
foreach ($f in $PackageRuntime) { Copy-Item "$($runtime.FullName)\$f" $package }
Copy-PackageTexts $root $package
Copy-Item "$source\LICENSE" "$package\licenses\llama.cpp and ggml.txt"
$lost = @(Get-LostLinks $package 'README.md')
if ($lost) { throw "README.md links to what is not in the package: $($lost -join ', ')" }

# the unit tests with exactly the libraries that are shipped
$old = $env:PATH
try {
    $env:PATH = "$package;$env:SystemRoot\System32"
    Invoke-Tool 'unit tests' { & "$mine\tridrake-tests.exe" | Select-Object -Last 3 }
    Invoke-Tool 'start tridrake.exe' { & "$package\tridrake.exe" --help | Select-Object -First 1 }
} finally { $env:PATH = $old }

Write-PackageList $package # now everything is there
$file = "$Work\$name.zip"
Compress-Archive -Path $package -DestinationPath $file -Force
"$((Get-FileHash $file -Algorithm SHA256).Hash.ToLower())  $name.zip" | Set-Content "$file.sha256" -Encoding ascii
Write-Host "== $file, $([math]::Round((Get-Item $file).Length / 1MB, 1)) MB"
