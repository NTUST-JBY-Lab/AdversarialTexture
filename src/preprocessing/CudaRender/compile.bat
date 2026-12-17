@REM # 如果 CMake 找不到 CUDA，
@REM # 可以加上 -T "cuda=C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.9" 來指定
@REM # -T 是 CMake 的 toolset 參數，會傳給 Visual Studio 產生器，用來指定要用哪一套編譯工具
@REM #
@REM # 如果改用 Ninja，要換成 -DCMAKE_CUDA_COMPILER=".../v12.9/bin/nvcc.exe"

mkdir build
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
