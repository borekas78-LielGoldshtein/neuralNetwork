`requirements.txt` - Python dependencies.

The C++ port in `cppPort/Neural` and uses NumCpp as a Git submodule.

Clone with the submodule:

git clone --recurse-submodules https://github.com/borekas78-LielGoldshtein/neuralNetwork.git

If you already cloned the repository:

git submodule update --init --recursive


Visual Studio: open `cppPort/Neural/Neural.sln`, select `x64`, and build.
VS Code: open `cppPort/Neural` and use the local build task, or build from a Developer PowerShell:
  msbuild cppPort\Neural\Neural.sln /p:Configuration=Debug /p:Platform=x64

Requires Visual Studio with the MSVC v145 toolset (Visual Studio 2026 Build Tools) and C++17 support.

