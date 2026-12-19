param([string]$Target='depthbench')
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $clang = '.tools/android-ndk-r29/toolchains/llvm/prebuilt/windows-x86_64/bin/clang++.exe'
    $ncnn = '.tools/ncnn-20261020-android-vulkan-shared/arm64-v8a'
    $flags = @('--target=aarch64-linux-android29', '-std=c++17', '-O3', '-fPIE', '-pie',
               '-ffunction-sections', '-fdata-sections', '-Wl,--gc-sections', '-Wl,-z,max-page-size=16384',
               '-Wall', '-Wextra', '-static-libstdc++', '-fopenmp', '-static-openmp',
               "-I$ncnn/include/ncnn", "-L$ncnn/lib", '-I.tools/ort/headers', '-L.tools/ort/jni/arm64-v8a')
    $libs = @('-lncnn',
              '-lonnxruntime','-landroid','-llog','-ldl','-lmediandk','-lEGL','-lGLESv3','-lneuralnetworks')
    & $clang @flags "$Target.cpp" @libs -o ".cache/$Target"
    if ($LASTEXITCODE -ne 0) { throw 'Android arm64 build failed' }
} finally { Pop-Location }
