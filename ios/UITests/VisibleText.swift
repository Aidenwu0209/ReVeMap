import Foundation
import ImageIO
import Vision

// Inspect the actual frame captured by simctl, including applications that render in landscape.
guard CommandLine.arguments.count > 2 else { exit(2) }
let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
      let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { exit(2) }
let expected = CommandLine.arguments.dropFirst(2)
let orientations: [CGImagePropertyOrientation] = [.up, .right, .left, .down]
var best = ""
var highest = -1
for orientation in orientations {
    let recognize = VNRecognizeTextRequest()
    recognize.recognitionLevel = .accurate
    recognize.recognitionLanguages = ["en-US"]
    let handler = VNImageRequestHandler(cgImage: image, orientation: orientation, options: [:])
    try handler.perform([recognize])
    let text = (recognize.results ?? []).compactMap { $0.topCandidates(1).first?.string }.joined(separator: "\n")
    let count = expected.filter { text.localizedCaseInsensitiveContains($0) }.count
    if count > highest { highest = count; best = text }
    if count == expected.count { break }
}
print(best)
exit(highest == expected.count ? 0 : 1)
