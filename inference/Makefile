# NMake Makefile: LibTorch 2.15 (CPU, Release) + OpenCV (prebuilt Windows release) with MSVC x64.
# Run `vs64` first so cl/link/nmake are on PATH.
#
#   nmake          build build\inference.exe and copy the LibTorch + OpenCV DLLs next to it
#   nmake run      build, then run it (nmake run ARGS="video.mp4" to pass arguments)
#   nmake clean    delete everything in build\

TORCH  = $(USERPROFILE)\libs\libtorch
# The official OpenCV Windows release, extracted into libs\ (it creates libs\opencv\build).
# OPENCV_VER is the number in build\x64\vc16\lib\opencv_world<VER>.lib (4.14.0 -> 4140).
OPENCV     = $(USERPROFILE)\libs\opencv\build
OPENCV_VER = 4140
OPENCV_BIN = $(OPENCV)\x64\vc16
BUILD  = build
TARGET = $(BUILD)\inference.exe
ARGS   =

# To add a source file: add its .obj here and a matching rule below.
OBJS = $(BUILD)\inference.obj

# Flags LibTorch requires (from libtorch\share\cmake): C++20, /permissive-, /EHsc, /bigobj,
# the release C runtime (/MD, to match the Release zip) and two defines.
# /external:I instead of /I marks LibTorch's headers as external, and /external:W0 silences
# the hundreds of warnings they produce, while /W3 still applies to your own code.
# /wd4267 (size_t -> int) hides a few left over from std templates LibTorch instantiates.
CXXFLAGS = /nologo /std:c++20 /permissive- /EHsc /bigobj /MD /O2 /W3 /wd4267 \
           /DUSE_DISTRIBUTED /DUSE_C10D_GLOO /external:W0 \
           /external:I"$(TORCH)\include" /external:I"$(TORCH)\include\torch\csrc\api\include" \
           /external:I"$(OPENCV)\include"

# opencv_world<VER>.lib is the release build. The ...d.lib next to it is the debug build,
# which needs /MDd and so can't be mixed with the release LibTorch.
LDFLAGS = /nologo /LIBPATH:"$(TORCH)\lib" /LIBPATH:"$(OPENCV_BIN)\lib"
LIBS    = torch.lib torch_cpu.lib c10.lib opencv_world$(OPENCV_VER).lib

all: $(TARGET) dlls

$(TARGET): $(OBJS)
	link $(LDFLAGS) $(OBJS) $(LIBS) /OUT:$(TARGET)

$(BUILD)\inference.obj: inference.cpp
	@if not exist $(BUILD) mkdir $(BUILD)
	cl $(CXXFLAGS) /c inference.cpp /Fo$(BUILD)\inference.obj

# Windows finds DLLs next to the .exe; /d only copies ones that are missing or newer.
# opencv_videoio_ffmpeg is loaded at runtime so cv::VideoCapture can read video files.
dlls:
	@xcopy /d /y /q "$(TORCH)\lib\*.dll" $(BUILD)\ >nul
	@xcopy /d /y /q "$(OPENCV_BIN)\bin\opencv_world$(OPENCV_VER).dll" $(BUILD)\ >nul
	@xcopy /d /y /q "$(OPENCV_BIN)\bin\opencv_videoio_ffmpeg$(OPENCV_VER)_64.dll" $(BUILD)\ >nul

run: all
	$(TARGET) $(ARGS)

clean:
	@if exist $(BUILD) del /q $(BUILD)\*
