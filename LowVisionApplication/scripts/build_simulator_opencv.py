"""Build the missing arm64 simulator slice of the pinned OpenCV release.

The official 4.12.0 iOS framework supplies arm64 devices and Intel simulators.
This builds only core/imgproc/PNG decoding for the Apple Silicon simulator.
"""
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
from prepare_ipad import APP, VENDOR, download


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True)


def main():
    source = download('opencv-4.12.0-source.zip',
        'https://github.com/opencv/opencv/archive/refs/tags/4.12.0.zip',
        'fa3faf7581f1fa943c9e670cf57dd6ba1c5b4178f363a188a2c8bff1eb28b7e4')
    work = VENDOR/'simulator-build'
    work.mkdir(exist_ok=True)
    if not (work/'opencv-4.12.0').exists():
        run('unzip', '-q', source, '-d', work)
    build = work/'build'
    options = dict(CMAKE_SYSTEM_NAME='iOS', CMAKE_OSX_SYSROOT='iphonesimulator',
        CMAKE_OSX_ARCHITECTURES='arm64', CMAKE_OSX_DEPLOYMENT_TARGET='17.0',
        CMAKE_BUILD_TYPE='Release', BUILD_LIST='core,imgproc,imgcodecs', BUILD_opencv_world='OFF',
        BUILD_SHARED_LIBS='OFF', BUILD_TESTS='OFF', BUILD_PERF_TESTS='OFF', BUILD_EXAMPLES='OFF',
        BUILD_opencv_apps='OFF', BUILD_opencv_gapi='OFF', WITH_ADE='OFF', WITH_IPP='OFF',
        WITH_ITT='OFF', WITH_OPENCL='OFF', WITH_JPEG='OFF', WITH_TIFF='OFF', WITH_WEBP='OFF',
        WITH_OPENJPEG='OFF', WITH_JASPER='OFF', WITH_OPENEXR='OFF', WITH_AVIF='OFF',
        WITH_PNG='ON', BUILD_PNG='ON', BUILD_ZLIB='ON')
    run('cmake', '-S', work/'opencv-4.12.0', '-B', build, *[f'-D{k}={v}' for k,v in options.items()])
    run('cmake', '--build', build, '-j', '4')
    package(build, work)
    run(sys.executable, APP/'scripts/generate_project.py')


def package(build, work):
    original = VENDOR/'opencv2.framework'
    frameworks = []
    for platform in ('device', 'simulator'):
        framework = work/platform/'opencv2.framework'
        framework.mkdir(parents=True, exist_ok=True)
        shutil.copytree(original/'Headers', framework/'Headers', dirs_exist_ok=True)
        binary = framework/'opencv2'
        if platform == 'device':
            run('lipo', original/'opencv2', '-thin', 'arm64', '-output', binary)
        else:
            libraries = sorted((build/'lib').glob('*.a')) + sorted((build/'3rdparty/lib').glob('*.a'))
            run('xcrun', 'libtool', '-static', '-o', binary, *libraries)
        with (framework/'Info.plist').open('wb') as stream:
            plistlib.dump(dict(CFBundleIdentifier='org.opencv.opencv2', CFBundleName='opencv2',
                CFBundleExecutable='opencv2', CFBundlePackageType='FMWK', CFBundleVersion='4.12.0',
                CFBundleShortVersionString='4.12.0', MinimumOSVersion='17.0',
                CFBundleSupportedPlatforms=['iPhoneOS' if platform=='device' else 'iPhoneSimulator']), stream)
        frameworks.append(framework)
    output = VENDOR/'opencv2.xcframework'
    if output.exists():
        shutil.rmtree(output)
    run('xcodebuild', '-create-xcframework', '-framework', frameworks[0], '-framework', frameworks[1], '-output', output)


if __name__ == '__main__':
    main()
