import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count > 1 else {
    fputs("Usage: macos_vision_ocr <image_path> [--json]\n", stderr)
    exit(2)
}

let imagePath = CommandLine.arguments[1]
let emitJson = CommandLine.arguments.contains("--json")
let url = URL(fileURLWithPath: imagePath)

guard let nsImage = NSImage(contentsOf: url),
      let cgImage = nsImage.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fputs("Failed to load image: \(imagePath)\n", stderr)
    exit(1)
}

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate
request.usesLanguageCorrection = true
request.recognitionLanguages = ["zh-Hans", "en-US"]

let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
do {
    try handler.perform([request])
    let observations = request.results ?? []
    if emitJson {
        var items: [[String: Any]] = []
        for obs in observations {
            if let top = obs.topCandidates(1).first {
                let box = obs.boundingBox
                items.append([
                    "text": top.string,
                    "confidence": Double(top.confidence),
                    "bbox": [box.origin.x, box.origin.y, box.size.width, box.size.height]
                ])
            }
        }
        let data = try JSONSerialization.data(withJSONObject: items, options: [])
        if let jsonStr = String(data: data, encoding: .utf8) {
            print(jsonStr)
        }
    } else {
        let lines: [String] = observations.compactMap { $0.topCandidates(1).first?.string }
        print(lines.joined(separator: " | "))
    }
} catch {
    fputs("Vision OCR failed: \(error)\n", stderr)
    exit(1)
}
