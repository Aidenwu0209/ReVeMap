import XCTest
import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif
@testable import ScanHistory

private final class StubProtocol: URLProtocol {
    static var handler: (URLRequest) throws -> (Int, Data) = { _ in throw URLError(.notConnectedToInternet) }
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }
    override func startLoading() {
        do {
            let (status, data) = try Self.handler(request)
            let response = HTTPURLResponse(url: request.url!, statusCode: status, httpVersion: nil, headerFields: nil)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)
        } catch { client?.urlProtocol(self, didFailWithError: error) }
    }
    override func stopLoading() {}
}

@MainActor
final class HistoryTests: XCTestCase {
    private func network() -> URLSession {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [StubProtocol.self]
        return URLSession(configuration: config)
    }
    private func data(_ value: Any) throws -> Data { try JSONSerialization.data(withJSONObject: value) }

    func testDetailPollingRefreshesCountsAndTimingWhilePreservingSelectedView() async throws {
        let session = network(); defer { session.invalidateAndCancel() }
        let store = SessionDetailStore(network: session)
        store.host = "workstation"; store.recordID = "scan_test"
        let first = try data(["status": "mapping", "capture": ["frames": 5], "view": "semantic_id"])
        let last = try data(["status": "completed", "capture": ["frames": 50], "view": "semantic_id",
                             "options": ["vlm": "chosen"],
                             "timeline": [["stage": "mapping", "seconds": 12.0]]])
        let catalog = try data(["revision": "1", "points": 100, "rgb_available": true, "classes": [], "instances": []] as [String: Any])
        let finalInstances = try data([["instance_id": 7, "semantic_name": "chair", "point_count": 90]])
        let finalCatalog = try data(["revision": "2", "points": 900, "rgb_available": true,
                                     "classes": [["kind": "class", "label_id": 5, "semantic_id": 5,
                                                   "semantic_name": "chair", "point_count": 90, "size_m": [1, 1, 1]]],
                                     "instances": []] as [String: Any])
        func install(_ status: Data, instances: Data = Data("[]".utf8), objects: Data) {
            StubProtocol.handler = { request in
                switch request.url!.lastPathComponent {
                case "status": return (200, status)
                case "instances": return (200, instances)
                case "objects": return (200, objects)
                default: throw URLError(.badURL)
                }
            }
        }
        install(first, objects: catalog)
        var pauses = 0
        await store.refreshUntilSettled {
            pauses += 1
            XCTAssertEqual(store.status?.capture?.frames, 5)
            await store.setView("rgb")
            install(last, instances: finalInstances, objects: finalCatalog)
        }
        XCTAssertEqual(pauses, 1)
        XCTAssertEqual(store.status?.capture?.frames, 50)
        XCTAssertEqual(store.status?.timeline?.first?.seconds, 12)
        XCTAssertEqual(store.status?.options?["vlm"]?.stringValue, "chosen")
        XCTAssertEqual(store.instances.first?.instance_id, 7)
        XCTAssertEqual(store.objects?.classes.first?.semantic_name, "chair")
        XCTAssertEqual(store.objects?.revision, "2")
        XCTAssertEqual(store.viewMode, "rgb")
        XCTAssertTrue(store.isTerminal)
    }

    func testDetailFailureRetriesAndCancellationStopsPolling() async {
        StubProtocol.handler = { _ in throw URLError(.notConnectedToInternet) }
        let session = network(); defer { session.invalidateAndCancel() }
        let store = SessionDetailStore(network: session)
        store.host = "workstation"; store.recordID = "scan_test"
        var pauses = 0
        await store.refreshUntilSettled {
            pauses += 1
            XCTAssertNotNil(store.errorText)
            throw CancellationError()
        }
        XCTAssertEqual(pauses, 1)
    }

    func testRetryReloadsSameViewerWithoutReloadingForLanguage() {
        let zh = URL(string: "http://receiver:8765/?session=a&embed=1&lang=zh")!
        let en = URL(string: "http://receiver:8765/?session=a&embed=1&lang=en")!
        let other = URL(string: "http://receiver:8765/?session=b&embed=1&lang=zh")!
        let initial = ViewerLoadRequest(url: zh, revision: 0)
        XCTAssertEqual(initial, ViewerLoadRequest(url: en, revision: 0))
        XCTAssertNotEqual(initial, ViewerLoadRequest(url: zh, revision: 1))
        XCTAssertNotEqual(initial, ViewerLoadRequest(url: other, revision: 0))
    }

    func testLegacyModeIsCommittedOnlyAfterMatchingResponse() async {
        let session = network(); defer { session.invalidateAndCancel() }
        let store = SessionDetailStore(network: session)
        store.host = "receiver"; store.recordID = "scan_20261201_120000_a"
        let token = String(repeating: "a", count: 48)
        var reply = (409, Data(#"{"error":"RGB not available"}"#.utf8))
        StubProtocol.handler = { request in
            if request.httpMethod == "GET" { return (200, Data("token='\(token)'".utf8)) }
            XCTAssertEqual(request.url?.path, "/s/scan_20261201_120000_a/api/view")
            XCTAssertEqual(request.value(forHTTPHeaderField: "X-Scan-Token"), token)
            return reply
        }
        await store.setView("rgb")
        XCTAssertEqual(store.viewMode, "semantic_id")
        XCTAssertNotNil(store.viewError)
        reply = (200, Data(#"{"view":"instance_id"}"#.utf8))
        await store.setView("rgb")
        XCTAssertEqual(store.viewMode, "semantic_id")
        XCTAssertNotNil(store.viewError)
        reply = (200, Data(#"{"view":"rgb"}"#.utf8))
        await store.setView("rgb")
        XCTAssertEqual(store.viewMode, "rgb")
        XCTAssertNil(store.viewError)
    }

    func testReceiverRestartRefreshesCredentialOnce() async {
        let session = network(); defer { session.invalidateAndCancel() }
        let store = SessionDetailStore(network: session)
        store.host = "receiver"; store.recordID = "scan_20261201_120000_a"
        let first = String(repeating: "a", count: 48), fresh = String(repeating: "b", count: 48)
        var gets = 0, posts = 0
        StubProtocol.handler = { request in
            if request.httpMethod == "GET" {
                gets += 1
                return (200, Data("token='\(gets == 1 ? first : fresh)'".utf8))
            }
            posts += 1
            let token = request.value(forHTTPHeaderField: "X-Scan-Token")
            return token == fresh ? (200, Data(#"{"view":"instance_id"}"#.utf8)) : (403, Data())
        }
        await store.setView("instance_id")
        XCTAssertEqual(gets, 2)
        XCTAssertEqual(posts, 2)
        XCTAssertEqual(store.viewMode, "instance_id")
        XCTAssertNil(store.viewError)
    }

    func testDetailReconnectsFromOfflineToCompleted() async throws {
        let session = network(); defer { session.invalidateAndCancel() }
        let store = SessionDetailStore(network: session)
        store.host = "receiver"; store.recordID = "scan_20261201_120000_a"
        StubProtocol.handler = { _ in throw URLError(.notConnectedToInternet) }
        var pauses = 0
        await store.refreshUntilSettled {
            pauses += 1
            XCTAssertNotNil(store.errorText)
            StubProtocol.handler = { request in
                switch request.url?.lastPathComponent {
                case "status": return (200, Data(#"{"status":"completed","cloud":{"points":256}}"#.utf8))
                case "instances": return (200, Data("[]".utf8))
                case "objects": return (404, Data())
                default: throw URLError(.badURL)
                }
            }
        }
        XCTAssertEqual(pauses, 1)
        XCTAssertEqual(store.status?.cloud?.points, 256)
        XCTAssertNil(store.errorText)
    }

    #if canImport(CryptoKit)
    func testInterruptedUploadResumesWithTheMissingFrameAndVerifiesReceipt() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = try LocalPacketStore(root: root)
        for index in 0..<2 { try store.write(Data("SGFIPD01-packet-\(index)".utf8)) }
        store.seal()
        let manifest = try store.manifest()
        let token = String(repeating: "a", count: 48)
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [StubProtocol.self]
        var accepted = Set<Int>(), attempted: [Int] = [], offline = true
        StubProtocol.handler = { request in
            let url = try XCTUnwrap(request.url)
            if request.httpMethod == "GET" { return (200, Data("token='\(token)'".utf8)) }
            XCTAssertEqual(request.value(forHTTPHeaderField: "X-Scan-Token"), token)
            if url.path == "/api/uploads" {
                let payload: [String: Any] = ["id":manifest.id, "sha256":manifest.sha256,
                                              "missing":manifest.frames.indices.filter { !accepted.contains($0) }]
                return (200, try JSONSerialization.data(withJSONObject: payload))
            }
            if url.path == "/api/uploads/\(manifest.id)/complete" {
                let receipt: [String: Any] = ["confirmed":true, "id":manifest.id, "frames":2,
                                              "bytes":manifest.frames.reduce(0) { $0 + $1.bytes },
                                              "sha256":manifest.sha256, "session":"scan_20261201_120000_a"]
                return (200, try JSONSerialization.data(withJSONObject: receipt))
            }
            let frame = try XCTUnwrap(Int(url.lastPathComponent))
            attempted.append(frame)
            if offline && frame == 1 { throw URLError(.networkConnectionLost) }
            accepted.insert(frame)
            return (200, Data("{}".utf8))
        }
        do {
            _ = try await RecordingUploader.upload(store: store, host: "receiver", configuration: config) { _,_ in }
            XCTFail("The interrupted upload should return an error")
        } catch {
            XCTAssertEqual(accepted, [0])
            XCTAssertEqual(store.packetCount, 2)
            XCTAssertFalse(FileManager.default.fileExists(atPath: store.directory.appendingPathComponent("upload_receipt.json").path))
        }
        offline = false
        let receipt = try await RecordingUploader.upload(store: store, host: "receiver", configuration: config) { _,_ in }
        XCTAssertEqual(receipt.sha256, manifest.sha256)
        XCTAssertEqual(attempted.filter { $0 == 0 }.count, 1)
        XCTAssertEqual(accepted, [0, 1])
        XCTAssertTrue(FileManager.default.fileExists(atPath: store.directory.appendingPathComponent("upload_receipt.json").path))
    }
    #endif
}
