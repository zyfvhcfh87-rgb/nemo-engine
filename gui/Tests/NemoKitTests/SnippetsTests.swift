import XCTest

@testable import NemoKit

final class SnippetsTests: XCTestCase {
    /// §7's code blocks in order: Hermes, OpenCode, pi, omp, Claude Code, curl.
    func designBlocks() throws -> [String] {
        let b = try Repo.codeBlocks("docs/design-gui-app.md", from: "## 7. Client wiring appendix", to: "## 8.")
        XCTAssertEqual(b.map(\.lang), ["yaml", "json", "json", "yaml", "bash", "bash"])
        return b.map(\.text)
    }

    /// The design's own values: port placeholder, model nemochonk-nano, context 131072, `<token>`.
    let designCtx = SnippetContext(port: 6366, modelID: "nemochonk-nano", ctx: 131_072, token: "<token>", apiKeyEnabled: false)

    func golden(_ s: String) -> String { s.replacingOccurrences(of: "<port>", with: "6366") }

    func testRendersTheDesignTextVerbatim() throws {
        let d = try designBlocks()
        XCTAssertEqual(Snippets.hermes(designCtx), golden(d[0]))
        XCTAssertEqual(Snippets.openCode(designCtx), golden(d[1]))
        XCTAssertEqual(Snippets.pi(designCtx), golden(d[2]))
        XCTAssertEqual(Snippets.ompModels(designCtx), golden(d[3]))
        XCTAssertEqual(Snippets.claudeCode(designCtx), golden(d[4]))
        XCTAssertEqual(Snippets.curl(designCtx), golden(d[5]))
    }

    /// Live values: the default 1M context on another port, auth off.
    func testLiveValues() {
        var c = NemoConfig()
        c.network.port = 7001
        let s = SnippetContext(config: c)
        XCTAssertEqual(s.token, "nemo-local")
        XCTAssertEqual(s.openAIBaseURL, "http://127.0.0.1:7001/v1")
        XCTAssertEqual(s.anthropicBaseURL, "http://127.0.0.1:7001")
        XCTAssertEqual(Snippets.hermes(s), """
        model:
          default: nemochonk-nano
          provider: nemo
          base_url: http://127.0.0.1:7001/v1
          api_mode: chat_completions
          api_key: nemo-local
        providers:
          nemo:
            api: http://127.0.0.1:7001/v1
            name: NemoEngine (local)
            transport: chat_completions
            default_model: nemochonk-nano
            context_length: 1048576
            api_key: nemo-local
            discover_models: false
            models:
              nemochonk-nano: { context_length: 1048576, supports_vision: false, supports_reasoning: true }

        """)
        XCTAssertTrue(Snippets.claudeCode(s).contains("CLAUDE_CODE_MAX_CONTEXT_TOKENS=1048576 "))
        XCTAssertTrue(Snippets.claudeCode(s).contains(#"ANTHROPIC_BASE_URL="http://127.0.0.1:7001""#))
        XCTAssertFalse(Snippets.claudeCode(s).contains("/v1"), "Claude Code base URL has no /v1")
        XCTAssertTrue(Snippets.pi(s).contains(#""contextWindow": 1048576"#))
        XCTAssertTrue(Snippets.openCode(s).contains(#""limit": { "context": 1048576, "output": 8192 }"#))
        XCTAssertEqual(Snippets.ompConfig(s), "modelRoles:\n  default: nemo/nemochonk-nano\n")
    }

    func testAPIKeyOnVariants() throws {
        var c = NemoConfig()
        c.network.apiKeyEnabled = true
        let placeholder = SnippetContext(config: c)
        XCTAssertEqual(placeholder.token, SnippetContext.keyPlaceholder)
        let omp = Snippets.ompModels(placeholder)
        XCTAssertFalse(omp.contains("auth: none"))
        XCTAssertTrue(omp.contains("    apiKey: YOUR_NEMO_API_KEY\n"))
        // a real key with characters that need escaping in each format
        let k = SnippetContext(config: c, includeKey: #"a"b$c'd\e"#)
        XCTAssertTrue(Snippets.claudeCode(k).contains(#"ANTHROPIC_AUTH_TOKEN="a\"b\$c'd\\e""#))
        XCTAssertTrue(Snippets.curl(k).contains(#"'authorization: Bearer a"b$c'\''d\e'"#))
        XCTAssertTrue(Snippets.openCode(k).contains(#""apiKey": "a\"b$c'd\\e""#))
        XCTAssertTrue(Snippets.hermes(k).contains(#"api_key: "a\"b$c'd\\e""#))
        // the JSON snippets stay valid JSON with any key
        XCTAssertNoThrow(try JSONValue.parse(Snippets.openCode(k)))
        XCTAssertNoThrow(try JSONValue.parse(Snippets.pi(k)))
        XCTAssertEqual(try JSONValue.parse(Snippets.pi(k))["providers"]?["nemo"]?["apiKey"], .string(#"a"b$c'd\e"#))
    }

    func testCards() {
        let cards = Snippets.cards(SnippetContext())
        XCTAssertEqual(cards.map(\.id), ["hermes", "opencode", "pi", "omp", "claude-code", "curl"])
        XCTAssertEqual(cards.first(where: { $0.id == "omp" })?.files.count, 2)
        XCTAssertEqual(cards.first(where: { $0.id == "claude-code" })?.test, .anthropicMessages)
        XCTAssertTrue(cards.allSatisfy { !$0.files.isEmpty && $0.files.allSatisfy { $0.text.hasSuffix("\n") } })
    }
}
