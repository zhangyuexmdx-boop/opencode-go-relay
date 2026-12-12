//! Anthropic Messages API <> OpenAI chat completions translation.

use serde_json::{json, Value};

fn text_of(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(items) => items
            .iter()
            .filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|b| b.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

fn stop_reason(finish: Option<&str>, has_tools: bool) -> &'static str {
    if has_tools {
        return "tool_use";
    }
    match finish {
        Some("length") => "max_tokens",
        Some("tool_calls") => "tool_use",
        _ => "end_turn",
    }
}

pub fn to_openai_request(body: &Value, stream: bool) -> Result<Value, String> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .ok_or("messages is required")?;

    let mut out_messages: Vec<Value> = Vec::new();

    if let Some(system) = body.get("system") {
        let text = text_of(system);
        if !text.is_empty() {
            out_messages.push(json!({ "role": "system", "content": text }));
        }
    }

    for message in messages {
        let role = message.get("role").and_then(Value::as_str).unwrap_or("user");
        let blocks = match message.get("content") {
            Some(Value::String(text)) => {
                out_messages.push(json!({ "role": role, "content": text }));
                continue;
            }
            Some(Value::Array(blocks)) => blocks,
            _ => continue,
        };

        if role == "assistant" {
            let mut text = String::new();
            let mut tool_calls = Vec::new();
            for block in blocks {
                match block.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = block.get("text").and_then(Value::as_str) {
                            text.push_str(t);
                        }
                    }
                    Some("tool_use") => tool_calls.push(json!({
                        "id": block.get("id").cloned().unwrap_or(Value::Null),
                        "type": "function",
                        "function": {
                            "name": block.get("name").cloned().unwrap_or(Value::Null),
                            "arguments": block.get("input").map(|i| i.to_string()).unwrap_or_else(|| "{}".to_string())
                        }
                    })),
                    _ => {}
                }
            }
            let mut msg = json!({ "role": "assistant" });
            msg["content"] = if text.is_empty() { Value::Null } else { json!(text) };
            if !tool_calls.is_empty() {
                msg["tool_calls"] = Value::Array(tool_calls);
            }
            out_messages.push(msg);
            continue;
        }

        let mut parts: Vec<Value> = Vec::new();
        let mut text = String::new();
        let mut tool_messages: Vec<Value> = Vec::new();
        for block in blocks {
            match block.get("type").and_then(Value::as_str) {
                Some("text") => {
                    if let Some(t) = block.get("text").and_then(Value::as_str) {
                        text.push_str(t);
                    }
                }
                Some("image") => {
                    if let Some(url) = image_url(block) {
                        parts.push(json!({ "type": "image_url", "image_url": { "url": url } }));
                    }
                }
                Some("tool_result") => {
                    let content = block
                        .get("content")
                        .map(text_of)
                        .filter(|t| !t.is_empty())
                        .unwrap_or_else(|| "".to_string());
                    tool_messages.push(json!({
                        "role": "tool",
                        "tool_call_id": block.get("tool_use_id").cloned().unwrap_or(Value::Null),
                        "content": content
                    }));
                }
                _ => {}
            }
        }
        if !text.is_empty() {
            if parts.iter().any(|p| p["type"] == "image_url") {
                parts.insert(0, json!({ "type": "text", "text": text }));
                out_messages.push(json!({ "role": "user", "content": parts }));
            } else {
                out_messages.push(json!({ "role": "user", "content": text }));
            }
        } else if !parts.is_empty() {
            out_messages.push(json!({ "role": "user", "content": parts }));
        }
        out_messages.extend(tool_messages);
    }

    let mut out = json!({
        "model": body.get("model").cloned().unwrap_or(Value::Null),
        "messages": out_messages,
        "stream": stream
    });
    for key in ["max_tokens", "temperature", "top_p"] {
        if let Some(value) = body.get(key) {
            out[key] = value.clone();
        }
    }
    if let Some(stop) = body.get("stop_sequences") {
        out["stop"] = stop.clone();
    }
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        let mapped: Vec<Value> = tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.get("name").cloned().unwrap_or(Value::Null),
                        "description": t.get("description").cloned().unwrap_or(Value::Null),
                        "parameters": t.get("input_schema").cloned().unwrap_or_else(|| json!({"type": "object"}))
                    }
                })
            })
            .collect();
        if !mapped.is_empty() {
            out["tools"] = Value::Array(mapped);
        }
    }
    match body.get("tool_choice") {
        Some(Value::String(kind)) => {
            out["tool_choice"] = match kind.as_str() {
                "any" => json!("required"),
                "auto" => json!("auto"),
                "none" => json!("none"),
                _ => json!("auto"),
            };
        }
        Some(Value::Object(obj)) if obj.get("type").and_then(Value::as_str) == Some("tool") => {
            out["tool_choice"] = json!({
                "type": "function",
                "function": { "name": obj.get("name").cloned().unwrap_or(Value::Null) }
            });
        }
        _ => {}
    }
    Ok(out)
}

fn image_url(block: &Value) -> Option<String> {
    let source = block.get("source")?;
    match source.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let media = source.get("media_type").and_then(Value::as_str).unwrap_or("image/png");
            let data = source.get("data").and_then(Value::as_str)?;
            Some(format!("data:{media};base64,{data}"))
        }
        Some("url") => source.get("url").and_then(Value::as_str).map(str::to_owned),
        _ => None,
    }
}

pub fn to_anthropic_response(openai: &Value) -> Value {
    let choice = &openai["choices"][0];
    let message = &choice["message"];
    let mut blocks: Vec<Value> = Vec::new();
    if let Some(text) = message.get("content").and_then(Value::as_str) {
        if !text.is_empty() {
            blocks.push(json!({ "type": "text", "text": text }));
        }
    }
    let mut has_tools = false;
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for call in calls {
            has_tools = true;
            let input = call["function"]["arguments"]
                .as_str()
                .and_then(|s| serde_json::from_str::<Value>(s).ok())
                .unwrap_or_else(|| json!({}));
            blocks.push(json!({
                "type": "tool_use",
                "id": call.get("id").cloned().unwrap_or(Value::Null),
                "name": call["function"]["name"].clone(),
                "input": input
            }));
        }
    }
    let finish = choice.get("finish_reason").and_then(Value::as_str);
    let usage = openai.get("usage").cloned().unwrap_or_else(|| json!({}));
    json!({
        "id": openai.get("id").cloned().unwrap_or_else(|| json!("msg_relay")),
        "type": "message",
        "role": "assistant",
        "model": openai.get("model").cloned().unwrap_or(Value::Null),
        "content": blocks,
        "stop_reason": stop_reason(finish, has_tools),
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": usage.get("prompt_tokens").cloned().unwrap_or(json!(0)),
            "output_tokens": usage.get("completion_tokens").cloned().unwrap_or(json!(0))
        }
    })
}

fn sse(event: &str, data: &Value) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

pub struct StreamTranslator {
    started: bool,
    text_started: bool,
    text_index: usize,
    tools: Vec<(u64, usize)>,
    stop: Option<String>,
    input_tokens: u64,
    output_tokens: u64,
    has_tokens: bool,
    id: String,
    model: String,
}

impl StreamTranslator {
    pub fn new(model: &str) -> Self {
        Self {
            started: false,
            text_started: false,
            text_index: 0,
            tools: Vec::new(),
            stop: None,
            input_tokens: 0,
            output_tokens: 0,
            has_tokens: false,
            id: format!("msg_{}", std::process::id()),
            model: model.to_string(),
        }
    }

    fn ensure_started(&mut self) -> String {
        if self.started {
            return String::new();
        }
        self.started = true;
        sse(
            "message_start",
            &json!({
                "type": "message_start",
                "message": {
                    "id": self.id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    "usage": { "input_tokens": 0, "output_tokens": 0 }
                }
            }),
        )
    }

    pub fn feed(&mut self, chunk: &Value) -> String {
        let mut out = self.ensure_started();
        if let Some(usage) = chunk.get("usage") {
            if let Some(n) = usage.get("prompt_tokens").and_then(Value::as_u64) {
                self.input_tokens = n;
                self.has_tokens = true;
            }
            if let Some(n) = usage.get("completion_tokens").and_then(Value::as_u64) {
                self.output_tokens = n;
                self.has_tokens = true;
            }
        }
        let Some(choice) = chunk.get("choices").and_then(|c| c.get(0)) else {
            return out;
        };
        if let Some(text) = choice["delta"].get("content").and_then(Value::as_str) {
            if !text.is_empty() {
                if !self.text_started {
                    self.text_started = true;
                    self.text_index = if self.tools.is_empty() { 0 } else { self.tools.len() };
                    out.push_str(&sse(
                        "content_block_start",
                        &json!({
                            "type": "content_block_start",
                            "index": self.text_index,
                            "content_block": { "type": "text", "text": "" }
                        }),
                    ));
                }
                out.push_str(&sse(
                    "content_block_delta",
                    &json!({
                        "type": "content_block_delta",
                        "index": self.text_index,
                        "delta": { "type": "text_delta", "text": text }
                    }),
                ));
            }
        }
        if let Some(calls) = choice["delta"].get("tool_calls").and_then(Value::as_array) {
            for call in calls {
                let openai_index = call.get("index").and_then(Value::as_u64).unwrap_or(0);
                let existing = self.tools.iter().find(|(i, _)| *i == openai_index).copied();
                let (_, block_index) = match existing {
                    Some(pair) => pair,
                    None => {
                        let block_index = if self.text_started {
                            self.tools.len() + 1
                        } else {
                            self.tools.len()
                        };
                        self.tools.push((openai_index, block_index));
                        let id = call.get("id").and_then(Value::as_str).unwrap_or("toolu_relay");
                        let name = call["function"]["name"].as_str().unwrap_or("");
                        out.push_str(&sse(
                            "content_block_start",
                            &json!({
                                "type": "content_block_start",
                                "index": block_index,
                                "content_block": {
                                    "type": "tool_use",
                                    "id": id,
                                    "name": name,
                                    "input": {}
                                }
                            }),
                        ));
                        (openai_index, block_index)
                    }
                };
                if let Some(args) = call["function"]["arguments"].as_str() {
                    if !args.is_empty() {
                        out.push_str(&sse(
                            "content_block_delta",
                            &json!({
                                "type": "content_block_delta",
                                "index": block_index,
                                "delta": { "type": "input_json_delta", "partial_json": args }
                            }),
                        ));
                    }
                }
            }
        }
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.stop = Some(reason.to_string());
        }
        out
    }

    pub fn finish(&mut self) -> String {
        let mut out = self.ensure_started();
        if self.text_started {
            out.push_str(&sse(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": self.text_index }),
            ));
        }
        for (_, index) in &self.tools {
            out.push_str(&sse(
                "content_block_stop",
                &json!({ "type": "content_block_stop", "index": index }),
            ));
        }
        let stop = stop_reason(self.stop.as_deref(), !self.tools.is_empty());
        out.push_str(&sse(
            "message_delta",
            &json!({
                "type": "message_delta",
                "delta": { "stop_reason": stop, "stop_sequence": Value::Null },
                "usage": { "output_tokens": self.output_tokens }
            }),
        ));
        out.push_str(&sse("message_stop", &json!({ "type": "message_stop" })));
        out
    }
}

pub fn estimate_tokens(body: &Value) -> u64 {
    fn walk(value: &Value, total: &mut usize) {
        match value {
            Value::String(s) => *total += s.chars().count(),
            Value::Array(items) => items.iter().for_each(|v| walk(v, total)),
            Value::Object(map) => map.values().for_each(|v| walk(v, total)),
            _ => {}
        }
    }
    let mut total = 0usize;
    walk(body, &mut total);
    ((total / 4).max(1)) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translates_system_messages_and_tools() {
        let body = json!({
            "model": "deepseek-v4.1-flash",
            "max_tokens": 512,
            "system": [{"type": "text", "text": "be nice"}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "hi"}]},
                {"role": "assistant", "content": [
                    {"type": "text", "text": "checking"},
                    {"type": "tool_use", "id": "tu1", "name": "run", "input": {"cmd": "ls"}}
                ]},
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "tu1", "content": "ok"}
                ]}
            ],
            "tools": [{"name": "run", "description": "run", "input_schema": {"type": "object"}}],
            "tool_choice": {"type": "tool", "name": "run"}
        });
        let openai = to_openai_request(&body, false).unwrap();
        assert_eq!(openai["messages"][0]["role"], "system");
        assert_eq!(openai["messages"][2]["tool_calls"][0]["function"]["name"], "run");
        assert_eq!(openai["messages"][3]["role"], "tool");
        assert_eq!(openai["tools"][0]["function"]["name"], "run");
        assert_eq!(openai["tool_choice"]["function"]["name"], "run");
        assert_eq!(openai["max_tokens"], 512);
    }

    #[test]
    fn translates_tool_response() {
        let upstream = json!({
            "id": "chatcmpl-1",
            "model": "m",
            "choices": [{"finish_reason": "tool_calls", "message": {
                "content": null,
                "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "run", "arguments": "{\"cmd\":\"ls\"}"}}]
            }}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}
        });
        let out = to_anthropic_response(&upstream);
        assert_eq!(out["content"][0]["type"], "tool_use");
        assert_eq!(out["content"][0]["input"]["cmd"], "ls");
        assert_eq!(out["stop_reason"], "tool_use");
        assert_eq!(out["usage"]["input_tokens"], 10);
    }

    #[test]
    fn streams_text_events() {
        let mut t = StreamTranslator::new("m");
        let first = t.feed(&json!({"choices": [{"delta": {"content": "he"}}]}));
        assert!(first.contains("message_start"));
        assert!(first.contains("content_block_start"));
        let second = t.feed(&json!({"choices": [{"delta": {"content": "llo"}, "finish_reason": "stop"}]}));
        assert!(second.contains("text_delta"));
        let end = t.finish();
        assert!(end.contains("content_block_stop"));
        assert!(end.contains("message_delta"));
        assert!(end.contains("message_stop"));
        assert!(end.contains("\"end_turn\""));
    }

    #[test]
    fn streams_tool_events() {
        let mut t = StreamTranslator::new("m");
        let a = t.feed(&json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "run", "arguments": "{\"cmd\""}}]}}]}));
        assert!(a.contains("tool_use"));
        assert!(a.contains("input_json_delta"));
        let b = t.feed(&json!({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": \"ls\"}"}}]}, "finish_reason": "tool_calls"}]}));
        assert!(b.contains("input_json_delta"));
        let end = t.finish();
        assert!(end.contains("\"tool_use\""));
    }

    #[test]
    fn estimates_tokens() {
        assert!(estimate_tokens(&json!({"messages": [{"content": "abcdefgh"}]})) >= 2);
    }
}
