use serde_json::{json, Value};
use std::path::Path;

use crate::extract;

const SERVER_NAME: &str = "pdf-oxide-mcp";
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");
const PROTOCOL_VERSION: &str = "2024-11-05";

/// Answer one message. `root` is the directory the server is limited to, if any.
pub fn handle_message(line: &str, root: Option<&Path>) -> Option<String> {
    let msg: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => {
            let resp = json!({
                "jsonrpc": "2.0",
                "id": null,
                "error": { "code": -32700, "message": format!("Parse error: {e}") }
            });
            return Some(resp.to_string());
        },
    };

    // A request without an `id` member is a notification, whatever its
    // method: "The Server MUST NOT reply to a Notification" (JSON-RPC 2.0
    // §4.1). An `id` of null is still a request and is answered.
    let id = msg.get("id").cloned()?;
    let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");

    let result = match method {
        "initialize" => handle_initialize(),
        "ping" => Ok(json!({})),
        "tools/list" => handle_tools_list(),
        "tools/call" => reporting_panics(|| handle_tools_call(&msg, root)),
        _ => Err((-32601, format!("Method not found: {method}"))),
    };

    let resp = match result {
        Ok(res) => json!({ "jsonrpc": "2.0", "id": id, "result": res }),
        Err((code, message)) => {
            json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
        },
    };

    Some(resp.to_string())
}

/// `call`, with a panic turned into an internal error (JSON-RPC 2.0 §5.1): one
/// file that cannot be read must not end the server for every other request.
/// The panic's message has gone to standard error.
fn reporting_panics(
    call: impl FnOnce() -> Result<Value, (i32, String)>,
) -> Result<Value, (i32, String)> {
    // Each call opens its own document, so nothing half-changed is seen again.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(call))
        .unwrap_or_else(|_| Err((-32603, "Internal error: the call failed unexpectedly".into())))
}

fn handle_initialize() -> Result<Value, (i32, String)> {
    Ok(json!({
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {
            "tools": {}
        },
        "serverInfo": {
            "name": SERVER_NAME,
            "version": SERVER_VERSION
        }
    }))
}

fn handle_tools_list() -> Result<Value, (i32, String)> {
    Ok(json!({
        "tools": [
            {
                "name": "extract",
                "description": "Extract text, markdown, or HTML from a PDF file. Writes output to a file and optionally extracts images.",
                "inputSchema": {
                    "type": "object",
                    "required": ["file_path", "output_path"],
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "Path to the PDF file to extract from"
                        },
                        "output_path": {
                            "type": "string",
                            "description": "Path to write extracted content to. A file already there is an error unless overwrite is true"
                        },
                        "format": {
                            "type": "string",
                            "enum": ["text", "markdown", "html", "structured"],
                            "default": "text",
                            "description": "Output format: text, markdown, html, or structured (StructuredPage JSON — typed regions with RegionRole kind and column_index, so two-column layouts come out as separate column blocks instead of line-interleaved)"
                        },
                        "pages": {
                            "type": "string",
                            "description": "Page range to extract, e.g. \"1-3,7,10-12\". Defaults to all pages."
                        },
                        "password": {
                            "type": "string",
                            "description": "Password for encrypted PDFs"
                        },
                        "images": {
                            "type": "boolean",
                            "default": false,
                            "description": "Extract images to files alongside the output"
                        },
                        "include_images": {
                            "type": "boolean",
                            "default": false,
                            "description": "Include the pages' images in markdown/html output"
                        },
                        "embed_images": {
                            "type": "boolean",
                            "default": true,
                            "description": "With include_images: embed images as base64 data URIs (true) or save them beside output_path and link them (false)"
                        },
                        "column_mode": {
                            "type": "string",
                            "enum": ["auto", "two", "single"],
                            "default": "auto",
                            "description": "Column detection for format=structured: auto (heuristic), two (force a two-column split for reference-edition layouts the heuristic is conservative about), or single (suppress columns). Applies to untagged/geometric pages only."
                        },
                        "overwrite": {
                            "type": "boolean",
                            "default": false,
                            "description": "Replace files already at output_path and at the paths of the extracted images"
                        }
                    }
                }
            },
            {
                "name": "classify",
                "description": "Cheap per-page text-vs-OCR classification (no OCR, no rasterisation). Returns JSON DocumentClassification with per-page kinds, pages_needing_ocr, and an aggregate summary — so an agent can decide whether/where OCR is needed before extracting.",
                "inputSchema": {
                    "type": "object",
                    "required": ["file_path"],
                    "properties": {
                        "file_path": { "type": "string", "description": "Path to the PDF file" },
                        "password": { "type": "string", "description": "Password for encrypted PDFs" }
                    }
                }
            },
            {
                "name": "auto",
                "description": "Auto-extract text: per-page text-vs-OCR routing with graceful native fallback (never an opaque OCR error). format=text returns assembled text; format=json returns rich per-page PageExtraction with per-region bbox + typed reason codes.",
                "inputSchema": {
                    "type": "object",
                    "required": ["file_path"],
                    "properties": {
                        "file_path": { "type": "string", "description": "Path to the PDF file" },
                        "format": {
                            "type": "string",
                            "enum": ["text", "json"],
                            "default": "text",
                            "description": "text (assembled) or json (rich PageExtraction[] with typed reasons)"
                        },
                        "pages": {
                            "type": "string",
                            "description": "Page range to extract, e.g. \"1-3,7,10-12\". Defaults to all pages."
                        },
                        "password": { "type": "string", "description": "Password for encrypted PDFs" }
                    }
                }
            }
        ]
    }))
}

fn handle_tools_call(msg: &Value, root: Option<&Path>) -> Result<Value, (i32, String)> {
    let params = msg.get("params").unwrap_or(&Value::Null);
    let tool_name = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
    let arguments = params.get("arguments").unwrap_or(&Value::Null);

    let outcome = match tool_name {
        "extract" => extract::run(arguments, root),
        "classify" => extract::classify(arguments, root),
        "auto" => extract::auto(arguments, root),
        _ => Err((-32602, format!("Unknown tool: {tool_name}"))),
    };
    // An unknown tool or invalid arguments (-32602) is a protocol error. A
    // failure while the tool runs — the PDF does not open, the password is
    // wrong, extraction or the write fails (-32603) — is the tool's result,
    // marked `isError`, so the model sees it and can act on it: MCP "tool
    // errors should be reported in the result object, not as MCP
    // protocol-level errors".
    match outcome {
        Err((-32603, message)) => Ok(json!({
            "content": [{ "type": "text", "text": message }],
            "isError": true
        })),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_response(line: &str) -> Value {
        let resp = handle_message(line, None).expect("expected a response");
        serde_json::from_str(&resp).expect("response should be valid JSON")
    }

    #[test]
    fn test_initialize() {
        let resp = parse_response(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","clientInfo":{"name":"test","version":"0.1"}}}"#,
        );
        assert_eq!(resp["jsonrpc"], "2.0");
        assert_eq!(resp["id"], 1);
        assert_eq!(resp["result"]["protocolVersion"], PROTOCOL_VERSION);
        assert_eq!(resp["result"]["serverInfo"]["name"], SERVER_NAME);
        assert!(resp.get("error").is_none());
    }

    #[test]
    fn test_ping() {
        let resp = parse_response(r#"{"jsonrpc":"2.0","id":42,"method":"ping"}"#);
        assert_eq!(resp["id"], 42);
        assert_eq!(resp["result"], json!({}));
    }

    #[test]
    fn test_tools_list() {
        let resp = parse_response(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#);
        let tools = resp["result"]["tools"].as_array().expect("tools array");
        // #517: `extract` (unchanged) + additive `classify` + `auto`.
        assert_eq!(tools.len(), 3);
        assert_eq!(tools[0]["name"], "extract");
        let required = tools[0]["inputSchema"]["required"]
            .as_array()
            .expect("required array");
        assert!(required.contains(&json!("file_path")));
        assert!(required.contains(&json!("output_path")));
        let overwrite = &tools[0]["inputSchema"]["properties"]["overwrite"];
        assert_eq!(overwrite["type"], "boolean");
        assert_eq!(overwrite["default"], false);
        let names: Vec<&str> = tools.iter().filter_map(|t| t["name"].as_str()).collect();
        assert!(names.contains(&"classify"));
        assert!(names.contains(&"auto"));
    }

    #[test]
    fn test_unknown_method() {
        let resp = parse_response(r#"{"jsonrpc":"2.0","id":5,"method":"foo/bar"}"#);
        assert_eq!(resp["error"]["code"], -32601);
        assert!(resp["error"]["message"]
            .as_str()
            .unwrap()
            .contains("foo/bar"));
    }

    #[test]
    fn test_parse_error() {
        let resp = parse_response("not json at all");
        assert_eq!(resp["error"]["code"], -32700);
    }

    #[test]
    fn test_initialized_notification_no_response() {
        let resp =
            handle_message(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#, None);
        assert!(resp.is_none());
    }

    /// A message without an `id` is a notification, whatever its method, and
    /// JSON-RPC 2.0 §4.1 says the server must not reply to one.
    #[test]
    fn test_a_notification_gets_no_response_whatever_its_method() {
        for line in [
            r#"{"jsonrpc":"2.0","method":"ping"}"#,
            r#"{"jsonrpc":"2.0","method":"tools/list"}"#,
            r#"{"jsonrpc":"2.0","method":"foo/bar"}"#,
        ] {
            assert!(handle_message(line, None).is_none(), "replied to {line}");
        }
    }

    #[test]
    fn test_unknown_tool() {
        let resp = parse_response(
            r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"bogus","arguments":{}}}"#,
        );
        assert_eq!(resp["error"]["code"], -32602);
        assert!(resp["error"]["message"].as_str().unwrap().contains("bogus"));
    }

    #[test]
    fn test_extract_missing_file_path() {
        let resp = parse_response(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"extract","arguments":{"output_path":"/tmp/out.txt"}}}"#,
        );
        assert_eq!(resp["error"]["code"], -32602);
        assert!(resp["error"]["message"]
            .as_str()
            .unwrap()
            .contains("file_path"));
    }

    #[test]
    fn test_extract_missing_output_path() {
        let resp = parse_response(
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"extract","arguments":{"file_path":"test.pdf"}}}"#,
        );
        assert_eq!(resp["error"]["code"], -32602);
        assert!(resp["error"]["message"]
            .as_str()
            .unwrap()
            .contains("output_path"));
    }

    #[test]
    fn test_a_pdf_that_does_not_open_is_a_tool_error() {
        let resp = parse_response(
            r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"extract","arguments":{"file_path":"/nonexistent/file.pdf","output_path":"/tmp/out.txt"}}}"#,
        );
        // A failure inside the tool is a tool result with `isError`, which
        // the model sees and can act on, not a JSON-RPC error.
        assert!(resp.get("error").is_none(), "reported as a protocol error: {resp}");
        assert_eq!(resp["result"]["isError"], true);
        assert!(resp["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Failed to open PDF"));
    }

    #[test]
    fn test_extract_invalid_format() {
        let resp = parse_response(
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"extract","arguments":{"file_path":"tests/fixtures/simple.pdf","output_path":"/tmp/out.txt","format":"csv"}}}"#,
        );
        assert_eq!(resp["error"]["code"], -32602);
        assert!(resp["error"]["message"].as_str().unwrap().contains("csv"));
    }

    #[test]
    fn test_response_has_jsonrpc_field() {
        let resp = parse_response(r#"{"jsonrpc":"2.0","id":99,"method":"ping"}"#);
        assert_eq!(resp["jsonrpc"], "2.0");
        assert_eq!(resp["id"], 99);
    }

    /// A tool that panics answers with an error (JSON-RPC 2.0 §5.1) instead of
    /// ending the server; a call that returns is passed on as it is.
    #[test]
    fn test_a_panic_in_a_tool_is_an_internal_error() {
        // The client is told that the tool failed, and not what the panic said.
        let failed = Err((-32603, "Internal error: the call failed unexpectedly".to_string()));
        assert_eq!(reporting_panics(|| panic!("secret detail")), failed);
        assert_eq!(reporting_panics(|| Ok(json!(7))), Ok(json!(7)));
        let refused = || Err((-32602, "refused".to_string()));
        assert_eq!(reporting_panics(refused), refused());
    }
}
