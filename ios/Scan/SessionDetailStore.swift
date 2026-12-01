import Foundation
import Observation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

struct ViewerLoadRequest: Equatable {
    let identity: URLComponents?
    let revision: Int

    init(url: URL, revision: Int) {
        var parts = URLComponents(url: url, resolvingAgainstBaseURL: false)
        parts?.queryItems?.removeAll { $0.name == "lang" }
        identity = parts
        self.revision = revision
    }
}

struct StageTiming: Codable, Identifiable {
    let stage: String
    let seconds: Double
    var id: String { stage }
}

struct DetailCapture: Codable {
    let frames: Int?
    let elapsed_s: Double?
    let valid_depth_fraction: Double?
    let fps: Double?
    let rejected_pairs: Int?
}

struct DetailMapping: Codable {
    let stages: [StageTiming]?
    let status: String?
}

struct DetailCloud: Codable {
    let points: Int?
}

enum FuzzyValue: Codable {
    case string(String)
    case bool(Bool)
    init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else {
            self = .string(try container.decode(String.self))
        }
    }
    var stringValue: String? {
        if case .string(let value) = self { return value }
        return nil
    }
}

struct TimelineEntry: Codable, Identifiable {
    let stage: String
    let seconds: Double
    var id: String { stage }
}

struct DetailStatus: Codable {
    let status: String
    let mode: String?
    let options: [String: FuzzyValue]?
    let capture: DetailCapture?
    let mapping: DetailMapping?
    let cloud: DetailCloud?
    let view: String?
    let timeline: [TimelineEntry]?
}

struct InstanceRow: Codable, Identifiable {
    let instance_id: Int
    let semantic_name: String
    let vlm_name: String?
    let point_count: Int
    var id: Int { instance_id }
}

struct CloudObject: Codable, Identifiable, Equatable {
    let kind: String
    let label_id: Int
    let semantic_id: Int
    let semantic_name: String
    let vlm_name: String?
    let point_count: Int
    let size_m: [Double]
    var id: String { "\(kind)-\(label_id)" }
    var title: String {
        let name = (vlm_name?.isEmpty == false && vlm_name != "unknown") ? vlm_name! : semantic_name
        let localized = L10n.semanticName(name)
        return kind == "instance" ? "\(localized) · #\(label_id)" : localized
    }
    var dimensions: String { size_m.map { String(format: "%.2f", $0) }.joined(separator: " × ") + " m" }
}

struct ObjectCatalog: Codable {
    let revision: String
    let points: Int
    let rgb_available: Bool
    let classes: [CloudObject]
    let instances: [CloudObject]
}

@MainActor @Observable
final class SessionDetailStore {
    var status: DetailStatus?
    var instances: [InstanceRow] = []
    var objects: ObjectCatalog?
    var objectError: String?
    var viewMode = "semantic_id"
    var busy = false
    var errorText: String?
    var viewError: String?
    var host = ""
    var recordID = ""
    private var token: String?
    private let network: URLSession
    private var revision = 0
    private var initializedView = false

    init(network: URLSession = .shared) { self.network = network }

    private func endpoint(_ path: String) throws -> URL {
        var parts = URLComponents()
        parts.scheme = "http"
        parts.host = host
        parts.port = 8765
        parts.path = path
        guard !host.isEmpty, let url = parts.url else { throw URLError(.badURL) }
        return url
    }

    var isTerminal: Bool {
        guard let status else { return false }
        return ["completed", "failed", "cancelled", "interrupted", "incomplete", "captured"].contains(status.status)
    }

    func refreshUntilSettled(pause: () async throws -> Void = {
        try await Task.sleep(nanoseconds: 3_000_000_000)
    }) async {
        while !Task.isCancelled {
            await load()
            guard !Task.isCancelled, !isTerminal || errorText != nil else { return }
            do { try await pause() } catch { return }
        }
    }

    private func fetch<T: Decodable>(_ type: T.Type, url: URL) async throws -> T {
        let request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 10)
        let (data, response) = try await network.data(for: request)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else { throw URLError(.badServerResponse) }
        try Task.checkCancellation()
        return try JSONDecoder().decode(type, from: data)
    }

    func load() async {
        revision += 1
        let requestRevision = revision
        let requestHost = host, requestRecord = recordID
        let base = "/s/\(requestRecord)/api/"
        do {
            let decoded = try await fetch(DetailStatus.self, url: endpoint(base + "status"))
            async let fetchedInstances = try? fetch([InstanceRow].self, url: endpoint(base + "instances"))
            async let fetchedObjects = try? fetch(ObjectCatalog.self, url: endpoint(base + "objects"))
            let (list, catalog) = await (fetchedInstances, fetchedObjects)
            guard !Task.isCancelled, revision == requestRevision, host == requestHost, recordID == requestRecord else { return }
            status = decoded
            errorText = list == nil ? L10n.t("实例加载失败，请刷新重试", "Instances could not be loaded. Refresh to retry.") : nil
            if !initializedView { viewMode = decoded.view ?? "semantic_id"; initializedView = true }
            if let list { instances = list }
            if let catalog { objects = catalog }
            objectError = catalog == nil ? L10n.t("暂时无法加载可选取物体", "Selectable objects are unavailable") : nil
        } catch {
            guard !Task.isCancelled, revision == requestRevision, host == requestHost, recordID == requestRecord else { return }
            errorText = L10n.t("无法加载会话数据", "Failed to load session")
        }
    }

    func loadObjects() async {
        await load()
    }

    func setView(_ mode: String) async {
        guard !busy else { return }
        viewError = nil
        if objects != nil { initializedView = true; viewMode = mode; return }
        busy = true
        defer { busy = false }
        do {
            let url = try endpoint("/s/\(recordID)/api/view")
            for attempt in 0..<2 {
                let credential = try await fetchToken()
                var request = URLRequest(url: url, timeoutInterval: 10)
                request.httpMethod = "POST"
                request.setValue(credential, forHTTPHeaderField: "X-Scan-Token")
                request.setValue("application/json", forHTTPHeaderField: "Content-Type")
                request.httpBody = try JSONEncoder().encode(["mode": mode])
                let (data, response) = try await network.data(for: request)
                try Task.checkCancellation()
                let code = (response as? HTTPURLResponse)?.statusCode
                if code == 403 && attempt == 0 { token = nil; continue }
                guard code == 200, try JSONDecoder().decode([String: String].self, from: data)["view"] == mode
                else { throw URLError(.badServerResponse) }
                initializedView = true
                viewMode = mode
                return
            }
        } catch {
            if !Task.isCancelled { viewError = L10n.t("视图未切换，请检查工作站后重试", "View unchanged. Check the workstation and retry.") }
        }
    }

    private func fetchToken() async throws -> String {
        if let token { return token }
        let (data, response) = try await network.data(for: URLRequest(url: endpoint("/"), cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 10))
        guard (response as? HTTPURLResponse)?.statusCode == 200,
              let html = String(data: data, encoding: .utf8),
              let range = html.range(of: "token='[0-9a-f]{48}'", options: .regularExpression)
        else { throw URLError(.badServerResponse) }
        let value = String(html[range].dropFirst(7).dropLast())
        token = value
        return value
    }
}
