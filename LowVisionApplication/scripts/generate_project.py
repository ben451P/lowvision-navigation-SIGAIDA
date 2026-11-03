"""Regenerate the dependency-free Xcode project after adding source files."""
from pathlib import Path
import hashlib
root = Path(__file__).resolve().parents[1]
source = root / 'ios/BlindNavigator'
def uid(name):
    return hashlib.sha1(name.encode()).hexdigest()[:24].upper()
objects = []
def obj(name, body):
    objects.append(f'{uid(name)} = {{ {body} }};')
    return uid(name)
refs, builds = [], []
for path in sorted(source.rglob('*')):
    if path.suffix not in ('.swift', '.h', '.hpp', '.mm', '.cpp'): continue
    rel = path.relative_to(root / 'ios').as_posix()
    kind = {'.swift': 'sourcecode.swift', '.h':'sourcecode.c.h', '.hpp':'sourcecode.cpp.h', '.mm':'sourcecode.cpp.objcpp', '.cpp':'sourcecode.cpp.cpp'}[path.suffix]
    ref = obj(rel, f'isa = PBXFileReference; lastKnownFileType = {kind}; path = "{rel}"; sourceTree = "<group>";')
    refs.append(ref)
    if path.suffix in ('.swift', '.mm', '.cpp'):
        builds.append(obj('build'+rel, f'isa = PBXBuildFile; fileRef = {ref};'))
product = obj('product', 'isa = PBXFileReference; explicitFileType = wrapper.application; path = BlindNavigator.app; sourceTree = BUILT_PRODUCTS_DIR;')
obj('group', f'isa = PBXGroup; children = ({",".join(refs+[product])}); sourceTree = "<group>";')
obj('sources', f'isa = PBXSourcesBuildPhase; buildActionMask = 2147483647; files = ({",".join(builds)}); runOnlyForDeploymentPostprocessing = 0;')
obj('frameworks', 'isa = PBXFrameworksBuildPhase; buildActionMask = 2147483647; files = (); runOnlyForDeploymentPostprocessing = 0;')
obj('resources', 'isa = PBXResourcesBuildPhase; buildActionMask = 2147483647; files = (); runOnlyForDeploymentPostprocessing = 0;')
settings = {
    'SDKROOT':'iphoneos', 'IPHONEOS_DEPLOYMENT_TARGET':'17.0', 'SWIFT_VERSION':'5.0',
    'CLANG_CXX_LANGUAGE_STANDARD':'"c++20"', 'CLANG_ENABLE_MODULES':'YES', 'CLANG_ENABLE_OBJC_ARC':'YES',
    'PRODUCT_BUNDLE_IDENTIFIER':'org.sigaida.BlindNavigator', 'PRODUCT_NAME':'"$(TARGET_NAME)"',
    'INFOPLIST_FILE':'BlindNavigator/Info.plist', 'GENERATE_INFOPLIST_FILE':'NO',
    'SWIFT_OBJC_BRIDGING_HEADER':'"BlindNavigator/Bridge/BlindNavigator-Bridging-Header.h"',
    'TARGETED_DEVICE_FAMILY':'1', 'CODE_SIGN_STYLE':'Automatic',
    'SUPPORTED_PLATFORMS':'"iphoneos iphonesimulator"', 'SUPPORTS_MACCATALYST':'NO',
    'ENABLE_USER_SCRIPT_SANDBOXING':'YES',
}
for mode in ('Debug', 'Release'):
    values = dict(settings, SWIFT_OPTIMIZATION_LEVEL='"-Onone"' if mode == 'Debug' else '"-O"', GCC_OPTIMIZATION_LEVEL='0' if mode=='Debug' else 's')
    obj('target'+mode, f'isa = XCBuildConfiguration; name = {mode}; buildSettings = {{'+''.join(f'{k} = {v};' for k,v in values.items())+'};')
    obj('project'+mode, f'isa = XCBuildConfiguration; name = {mode}; buildSettings = {{}};')
for level in ('target','project'):
    obj(level+'configs', f'isa = XCConfigurationList; buildConfigurations = ({uid(level+"Debug")},{uid(level+"Release")}); defaultConfigurationIsVisible = 0; defaultConfigurationName = Release;')
obj('target', f'isa = PBXNativeTarget; buildConfigurationList = {uid("targetconfigs")}; buildPhases = ({uid("sources")},{uid("frameworks")},{uid("resources")}); buildRules = (); dependencies = (); name = BlindNavigator; productName = BlindNavigator; productReference = {product}; productType = "com.apple.product-type.application";')
obj('project', f'isa = PBXProject; attributes = {{ LastUpgradeCheck = 1600; }}; buildConfigurationList = {uid("projectconfigs")}; compatibilityVersion = "Xcode 14.0"; developmentRegion = en; hasScannedForEncodings = 0; knownRegions = (en,Base); mainGroup = {uid("group")}; projectDirPath = ""; projectRoot = ""; targets = ({uid("target")});')
project = root/'ios/BlindNavigator.xcodeproj'
(project/'project.pbxproj').write_text('// !$*UTF8*$!\n{ archiveVersion = 1; classes = {}; objectVersion = 56; objects = {\n'+'\n'.join(objects)+f'\n}}; rootObject = {uid("project")}; }}\n')
(project/'xcshareddata/xcschemes/BlindNavigator.xcscheme').write_text(f'''<?xml version="1.0" encoding="UTF-8"?>
<Scheme LastUpgradeVersion="1600" version="1.3">
<BuildAction parallelizeBuildables="YES" buildImplicitDependencies="YES"><BuildActionEntries><BuildActionEntry buildForTesting="YES" buildForRunning="YES" buildForProfiling="YES" buildForArchiving="YES" buildForAnalyzing="YES"><BuildableReference BuildableIdentifier="primary" BlueprintIdentifier="{uid('target')}" BuildableName="BlindNavigator.app" BlueprintName="BlindNavigator" ReferencedContainer="container:BlindNavigator.xcodeproj"/></BuildActionEntry></BuildActionEntries></BuildAction>
<LaunchAction buildConfiguration="Debug" selectedDebuggerIdentifier="Xcode.DebuggerFoundation.Debugger.LLDB" selectedLauncherIdentifier="Xcode.IDEFoundation.Launcher.LLDB" launchStyle="0" useCustomWorkingDirectory="NO" ignoresPersistentStateOnLaunch="NO" debugDocumentVersioning="YES" allowLocationSimulation="YES"><BuildableProductRunnable runnableDebuggingMode="0"><BuildableReference BuildableIdentifier="primary" BlueprintIdentifier="{uid('target')}" BuildableName="BlindNavigator.app" BlueprintName="BlindNavigator" ReferencedContainer="container:BlindNavigator.xcodeproj"/></BuildableProductRunnable></LaunchAction>
<AnalyzeAction buildConfiguration="Debug"/><ArchiveAction buildConfiguration="Release" revealArchiveInOrganizer="YES"/>
</Scheme>''')
