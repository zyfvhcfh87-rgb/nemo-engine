import Foundation

/// Client wiring snippets (design §7), rendered from the live port, model id, context window and
/// key. The text is §7's verbatim with `<port>`, `<token>`, the model id and the context window
/// (131072 in the design) substituted; tests/NemoKitTests/SnippetsTests.swift compares the
/// rendering against the design document's own code blocks.
public struct SnippetContext: Sendable, Equatable {
    public var host: String
    public var port: Int
    public var modelID: String
    public var ctx: Int
    /// What goes where §7 says `<token>`: any non-empty string while the API key is off.
    public var token: String
    public var apiKeyEnabled: Bool

    public init(host: String = "127.0.0.1", port: Int = 6366, modelID: String = "nemochonk-nano", ctx: Int = 1_048_576,
                token: String = SnippetContext.keyOffToken, apiKeyEnabled: Bool = false) {
        self.host = host
        self.port = port
        self.modelID = modelID
        self.ctx = ctx
        self.token = token
        self.apiKeyEnabled = apiKeyEnabled
    }

    /// Dummy token for clients that insist on one while auth is off.
    public static let keyOffToken = "nemo-local"
    /// Shown instead of the real key unless the user asks to include it.
    public static let keyPlaceholder = "YOUR_NEMO_API_KEY"

    public init(config c: NemoConfig, includeKey key: String? = nil) {
        let token = c.network.apiKeyEnabled ? (key ?? SnippetContext.keyPlaceholder) : SnippetContext.keyOffToken
        self.init(host: "127.0.0.1", port: c.network.port, modelID: "nemochonk-nano", ctx: c.model.ctx, token: token,
                  apiKeyEnabled: c.network.apiKeyEnabled)
    }

    public var openAIBaseURL: String { "http://\(host):\(port)/v1" }
    public var anthropicBaseURL: String { "http://\(host):\(port)" }
}

public struct SnippetFile: Sendable, Equatable, Identifiable {
    public let path: String       // where it goes ("~/.hermes/config.yaml"), or "shell"
    public let language: String   // yaml | json | bash
    public let text: String
    public var id: String { path }
}

public struct ClientCard: Sendable, Equatable, Identifiable {
    public enum Test: String, Sendable { case openAIChat, anthropicMessages, models }
    public let id: String
    public let title: String
    public let api: String
    public let needsTools: String
    public let notes: [String]
    public let files: [SnippetFile]
    public let test: Test
}

public enum Snippets {
    // MARK: escaping (only matters for a real key; the placeholders are plain)
    static func jsonInner(_ s: String) -> String {
        var out = ""
        JSONValue.quote(s, into: &out)
        return String(out.dropFirst().dropLast())
    }
    static func yamlScalar(_ s: String) -> String {
        let plain = s.allSatisfy { $0.isLetter || $0.isNumber || "-_./+=<>".contains($0) } && !s.isEmpty && s.first != ">"
        if plain { return s }
        var out = ""
        JSONValue.quote(s, into: &out)   // a JSON string is a valid YAML double-quoted scalar
        return out
    }
    static func shellDQ(_ s: String) -> String {
        var o = ""
        for ch in s {
            if "\\\"$`".contains(ch) { o.append("\\") }
            o.append(ch)
        }
        return o
    }
    static func shellSQ(_ s: String) -> String { s.replacingOccurrences(of: "'", with: "'\\''") }

    // MARK: renderers

    public static func hermes(_ c: SnippetContext) -> String {
        let m = c.modelID, t = yamlScalar(c.token)
        return """
        model:
          default: \(m)
          provider: nemo
          base_url: \(c.openAIBaseURL)
          api_mode: chat_completions
          api_key: \(t)
        providers:
          nemo:
            api: \(c.openAIBaseURL)
            name: NemoEngine (local)
            transport: chat_completions
            default_model: \(m)
            context_length: \(c.ctx)
            api_key: \(t)
            discover_models: false
            models:
              \(m): { context_length: \(c.ctx), supports_vision: false, supports_reasoning: true }

        """
    }

    public static func openCode(_ c: SnippetContext) -> String {
        let m = jsonInner(c.modelID), t = jsonInner(c.token)
        return """
        { "$schema": "https://opencode.ai/config.json",
          "model": "nemo/\(m)",
          "provider": { "nemo": {
            "name": "NemoEngine (local)", "npm": "@ai-sdk/openai-compatible",
            "options": { "baseURL": "\(c.openAIBaseURL)", "apiKey": "\(t)", "chunkTimeout": 900000, "timeout": false },
            "models": { "\(m)": { "name": "NemoChonk Nano", "limit": { "context": \(c.ctx), "output": 8192 },
              "modalities": { "input": ["text"], "output": ["text"] }, "reasoning": true, "temperature": true, "tool_call": true } } } } }

        """
    }

    public static func pi(_ c: SnippetContext) -> String {
        let m = jsonInner(c.modelID), t = jsonInner(c.token)
        return """
        { "providers": { "nemo": {
            "baseUrl": "\(c.openAIBaseURL)", "api": "openai-completions", "apiKey": "\(t)",
            "models": [ { "id": "\(m)", "name": "NemoChonk Nano (local)", "reasoning": true,
              "thinkingLevelMap": { "off": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max" },
              "input": ["text"], "contextWindow": \(c.ctx), "maxTokens": 8192 } ] } } }

        """
    }

    public static func ompModels(_ c: SnippetContext) -> String {
        let auth = c.apiKeyEnabled
            ? "apiKey: \(yamlScalar(c.token))"
            : "auth: none                 # with the API key on: remove this line and add `apiKey: <token>`"
        return """
        providers:
          nemo:
            baseUrl: \(c.openAIBaseURL)
            api: openai-completions
            \(auth)
            compat:
              supportsMidConversationSystem: true
            models:
              - id: \(c.modelID)
                name: NemoChonk Nano (local)
                reasoning: true
                input: [text]
                contextWindow: \(c.ctx)
                maxTokens: 8192

        """
    }

    /// `~/.omp/agent/config.yml`: `modelRoles.default: nemo/<model>`.
    public static func ompConfig(_ c: SnippetContext) -> String {
        """
        modelRoles:
          default: nemo/\(c.modelID)

        """
    }

    public static func claudeCode(_ c: SnippetContext) -> String {
        let m = shellDQ(c.modelID), t = shellDQ(c.token)
        return """
        nemo-claude() {
          ANTHROPIC_BASE_URL="\(c.anthropicBaseURL)" ANTHROPIC_AUTH_TOKEN="\(t)" \\
          ANTHROPIC_MODEL="\(m)" ANTHROPIC_DEFAULT_OPUS_MODEL="\(m)" \\
          ANTHROPIC_DEFAULT_SONNET_MODEL="\(m)" ANTHROPIC_DEFAULT_HAIKU_MODEL="\(m)" \\
          CLAUDE_CODE_SUBAGENT_MODEL="\(m)" \\
          CLAUDE_CODE_MAX_CONTEXT_TOKENS=\(c.ctx) CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192 \\
          CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1 CLAUDE_CODE_ATTRIBUTION_HEADER=0 \\
          claude "$@"
        }

        """
    }

    public static func curl(_ c: SnippetContext) -> String {
        let m = jsonInner(c.modelID), t = shellSQ(c.token)
        return """
        curl -N \(c.openAIBaseURL)/chat/completions -H 'content-type: application/json' -H 'authorization: Bearer \(t)' \\
          -d '{"model":"\(m)","stream":true,"reasoning_effort":"low","messages":[{"role":"user","content":"Why is the sky blue?"}]}'
        curl -N \(c.openAIBaseURL)/messages -H 'content-type: application/json' -H 'x-api-key: \(t)' -H 'anthropic-version: 2023-06-01' \\
          -d '{"model":"\(m)","max_tokens":512,"stream":true,"messages":[{"role":"user","content":"Why is the sky blue?"}]}'
        curl \(c.openAIBaseURL)/models

        """
    }

    // MARK: cards (§7 table + notes)

    public static func cards(_ c: SnippetContext) -> [ClientCard] {
        [
            ClientCard(
                id: "hermes", title: "Hermes Agent", api: "OpenAI chat", needsTools: "yes",
                notes: ["Rejects a context below 64 000 at startup; honours Retry-After."],
                files: [SnippetFile(path: "~/.hermes/config.yaml", language: "yaml", text: hermes(c))], test: .openAIChat),
            ClientCard(
                id: "opencode", title: "OpenCode", api: "OpenAI chat", needsTools: "yes",
                notes: [
                    "Set chunkTimeout high and timeout: false for long prefills.",
                    "Newer OpenCode docs rename provider/npm/options to providers/package/settings — use whichever the installed version accepts.",
                ],
                files: [SnippetFile(path: "~/.config/opencode/opencode.json", language: "json", text: openCode(c))], test: .openAIChat),
            ClientCard(
                id: "pi", title: "pi", api: "OpenAI chat (openai-completions)", needsTools: "yes",
                notes: ["pi needs a dummy apiKey."],
                files: [SnippetFile(path: "~/.pi/agent/models.json", language: "json", text: pi(c))], test: .openAIChat),
            ClientCard(
                id: "omp", title: "omp", api: "OpenAI chat (openai-completions)", needsTools: "yes",
                notes: ["omp accepts auth: none.", "Then set the default role in config.yml."],
                files: [
                    SnippetFile(path: "~/.omp/agent/models.yml", language: "yaml", text: ompModels(c)),
                    SnippetFile(path: "~/.omp/agent/config.yml", language: "yaml", text: ompConfig(c)),
                ], test: .openAIChat),
            ClientCard(
                id: "claude-code", title: "Claude Code", api: "Anthropic messages", needsTools: "yes, in practice",
                notes: [
                    "Add the function to your shell profile; run nemo-claude instead of claude. Base URL has no /v1.",
                    "CLAUDE_CODE_MAX_CONTEXT_TOKENS must equal the server's context window (\(c.ctx)).",
                    "Needs the Anthropic API (/v1/messages, P2) and tool calling; Anthropic documents non-Claude models behind a gateway as unsupported.",
                ],
                files: [SnippetFile(path: "shell function (~/.zshrc)", language: "bash", text: claudeCode(c))], test: .anthropicMessages),
            ClientCard(
                id: "curl", title: "curl", api: "OpenAI + Anthropic", needsTools: "no",
                notes: ["The /v1/messages example needs the Anthropic API (P2)."],
                files: [SnippetFile(path: "terminal", language: "bash", text: curl(c))], test: .models),
        ]
    }
}
