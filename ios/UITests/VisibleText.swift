import Foundation
import ImageIO
import Vision

// Verify both the controls and their placement on the unrotated portrait display.
guard CommandLine.arguments.count >= 5,
      let maximumAnchorTop = Double(CommandLine.arguments[3]) else { exit(2) }
let url = URL(fileURLWithPath: CommandLine.arguments[1])
let reportURL = URL(fileURLWithPath: CommandLine.arguments[2])
guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
      let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { exit(2) }
let expected = CommandLine.arguments.dropFirst(4)
let anchor = CommandLine.arguments[4]
let recognize = VNRecognizeTextRequest()
recognize.recognitionLevel = .accurate
recognize.recognitionLanguages = ["en-US"]
try VNImageRequestHandler(cgImage: image, orientation: .up, options: [:]).perform([recognize])
let observations = recognize.results ?? []
let text = observations.compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n")
let anchorTop = observations.compactMap { observation -> Double? in
    guard observation.topCandidates(1).first?.string.localizedCaseInsensitiveContains(anchor) == true else {
        return nil
    }
    return 1 - Double(observation.boundingBox.maxY)
}.min()

struct PortraitReport: Encodable {
    let width: Int, height: Int
    let anchor: String
    let topFraction: Double?
    let maxTopFraction: Double
}
let report = PortraitReport(width: image.width, height: image.height, anchor: anchor,
                            topFraction: anchorTop, maxTopFraction: maximumAnchorTop)
try JSONEncoder().encode(report).write(to: reportURL)
print(text)
let labelsVisible = expected.allSatisfy { text.localizedCaseInsensitiveContains($0) }
exit(image.height > image.width && labelsVisible && (anchorTop ?? 1) <= maximumAnchorTop ? 0 : 1)
