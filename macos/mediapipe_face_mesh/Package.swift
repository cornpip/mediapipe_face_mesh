// swift-tools-version: 5.9

import PackageDescription

let package = Package(
    name: "mediapipe_face_mesh",
    platforms: [
        .macOS("10.15")
    ],
    products: [
        // Dynamic, so the plugin stays its own framework and Dart opens it by name.
        .library(name: "mediapipe-face-mesh", type: .dynamic, targets: ["mediapipe_face_mesh"])
    ],
    dependencies: [
        .package(name: "FlutterFramework", path: "../FlutterFramework")
    ],
    targets: [
        .target(
            name: "mediapipe_face_mesh",
            dependencies: [
                .product(name: "FlutterFramework", package: "FlutterFramework"),
                "TensorFlowLiteC",
            ],
            resources: [
                .process("PrivacyInfo.xcprivacy")
            ],
            cxxSettings: [
                // All build types. The defaults are -O0 for debug and -Os for release.
                .unsafeFlags(["-O3"])
            ],
            linkerSettings: [
                .linkedFramework("CoreFoundation")
            ]
        ),
        .binaryTarget(
            name: "TensorFlowLiteC",
            path: "Frameworks/TensorFlowLiteC.xcframework"
        )
    ],
    cxxLanguageStandard: .cxx17
)
