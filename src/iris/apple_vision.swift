// apple_vision.swift — Apple's on-device Vision requests, one JSON line in, one JSON line out.
//
// The child process of iris/apple_vision.py (port 1224). It stays alive so the models
// stay loaded: the first text recognition after start takes about 46 s on the Mac Studio,
// every later one about 0.3 s. Swift because these are the Swift-only Vision requests of
// macOS 15+ (CalculateImageAestheticsScoresRequest and friends). No packages, no network.
//
// Built by apple_vision.py with `swiftc -O` into ~/.iris/bin/apple_vision whenever this
// file is newer than the binary.
//
// stdin, one request per line:
//   {"op": "aesthetics" | "ocr" | "labels" | "featureprint", "path": "/abs/file"}
//   ocr also takes "languages": ["en-US", ...], "detect_language": bool,
//   "language_correction": bool and "level": "accurate" | "fast". Each one absent
//   leaves Vision's own default, except level, which is accurate.
// stdout, one answer per line:
//   {"ok": true, ...result}  or  {"ok": false, "error": "...", "unreadable": bool}
// "unreadable" is true when the file is not an image Vision can open (a 422 upstream).

import CoreGraphics
import Foundation
import ImageIO
import Vision

struct Failure: Error {
    let message: String
    let unreadable: Bool
}

func emit(_ obj: [String: Any]) {
    let data = try! JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys])
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data([0x0A]))
}

/// Pixel size of the image, which is also the check that it is an image at all.
func imageSize(_ url: URL) throws -> (Int, Int) {
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
        CGImageSourceGetCount(src) > 0,
        let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
        let w = props[kCGImagePropertyPixelWidth] as? Int,
        let h = props[kCGImagePropertyPixelHeight] as? Int
    else {
        throw Failure(message: "not an image Vision can open", unreadable: true)
    }
    return (w, h)
}

func aesthetics(_ url: URL) async throws -> [String: Any] {
    let request = CalculateImageAestheticsScoresRequest()
    let obs = try await request.perform(on: url)
    return [
        "overall_score": Double(obs.overallScore), "is_utility": obs.isUtility,
        "revision": String(describing: request.revision),
    ]
}

func ocr(_ url: URL, _ req: [String: Any]) async throws -> [String: Any] {
    var request = RecognizeTextRequest()
    request.recognitionLevel = (req["level"] as? String) == "fast" ? .fast : .accurate
    if let langs = req["languages"] as? [String], !langs.isEmpty {
        request.recognitionLanguages = langs.map { Locale.Language(identifier: $0) }
    }
    if let detect = req["detect_language"] as? Bool {
        request.automaticallyDetectsLanguage = detect
    }
    if let correct = req["language_correction"] as? Bool {
        request.usesLanguageCorrection = correct
    }
    let observations = try await request.perform(on: url)
    var lines: [[String: Any]] = []
    for o in observations {
        guard let top = o.topCandidates(1).first else { continue }
        // Vision's box has its origin at the lower left; this reports the upper left,
        // as fractions of the image's width and height.
        let b = o.boundingBox.cgRect
        lines.append([
            "text": top.string,
            "confidence": Double(top.confidence),
            "box": [
                "x": Double(b.minX), "y": Double(1 - b.maxY),
                "width": Double(b.width), "height": Double(b.height),
            ],
        ])
    }
    return [
        "lines": lines, "line_count": lines.count,
        "revision": String(describing: request.revision),
    ]
}

func labels(_ url: URL) async throws -> [String: Any] {
    let request = ClassifyImageRequest()
    let observations = try await request.perform(on: url)
    let sorted = observations.sorted { $0.confidence > $1.confidence }
    return [
        "labels": sorted.map { ["label": $0.identifier, "confidence": Double($0.confidence)] },
        "revision": String(describing: request.revision),
    ]
}

func featurePrint(_ url: URL) async throws -> [String: Any] {
    let request = GenerateImageFeaturePrintRequest()
    let obs = try await request.perform(on: url)
    let n = obs.elementCount
    var vector: [Double] = []
    vector.reserveCapacity(n)
    switch obs.elementType {
    case .float:
        obs.data.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Float.self)
            for i in 0..<n { vector.append(Double(p[i])) }
        }
    case .double:
        obs.data.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: Double.self)
            for i in 0..<n { vector.append(p[i]) }
        }
    default:
        throw Failure(message: "feature print has an element type this helper does not know", unreadable: false)
    }
    return ["vector": vector, "dim": n, "revision": String(describing: request.revision)]
}

func handle(_ line: String) async -> [String: Any] {
    guard let data = line.data(using: .utf8),
        let req = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
        let op = req["op"] as? String, let path = req["path"] as? String
    else {
        return ["ok": false, "error": "request is not {op, path} JSON", "unreadable": false]
    }
    let url = URL(fileURLWithPath: path)
    do {
        let (w, h) = try imageSize(url)
        var out: [String: Any]
        switch op {
        case "aesthetics": out = try await aesthetics(url)
        case "ocr": out = try await ocr(url, req)
        case "labels": out = try await labels(url)
        case "featureprint": out = try await featurePrint(url)
        default: return ["ok": false, "error": "unknown op \(op)", "unreadable": false]
        }
        out["ok"] = true
        out["os_version"] = ProcessInfo.processInfo.operatingSystemVersionString
        out["image_width"] = w
        out["image_height"] = h
        return out
    } catch let f as Failure {
        return ["ok": false, "error": f.message, "unreadable": f.unreadable]
    } catch {
        return ["ok": false, "error": "\(error)", "unreadable": false]
    }
}

setvbuf(stdout, nil, _IONBF, 0)
while let line = readLine(strippingNewline: true) {
    if line.isEmpty { continue }
    emit(await handle(line))
}
