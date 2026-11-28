//! Parser handlers for function calls and reasoning extraction: a parser name that a Symphony
//! table answers to is read by that table, any other name by the older parser of that name. A
//! text over 4 MiB is read as if no table answered to its name.

use std::sync::Arc;

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use openai_protocol::{
    chat::ChatCompletionMessage,
    parser::{ParseFunctionCallRequest, SeparateReasoningRequest},
};
use symphony::{adapt, Declared, Engine, EngineFinish, Events, Format, Input, ParseError, Parser};
use tracing::error;

use crate::{
    app_context::AppContext,
    routers::grpc::{regular::symphony::asked, utils::answering_to},
};

/// The size past which the older reasoning parsers, and one older tool-call parser, refuse a
/// whole text: a longer text is left to the older parser of its name.
const WHOLE_TEXT_LIMIT: usize = 4 * 1024 * 1024;

/// The table that reads `text` under the parser name `name`: the one that answers to the name
/// (its own name, or an older parser's whose format it reads), cut to what the route asks of it,
/// without its calls or without its thought. `None` for a name no table answers to, and for a
/// text over [`WHOLE_TEXT_LIMIT`]: the route then answers as it did before, by the older parser
/// of that name or with the refusal of a name that parser's registry does not hold.
fn table_for(name: &str, text: &str, no_calls: bool, no_reasoning: bool) -> Option<Arc<Format>> {
    if text.len() > WHOLE_TEXT_LIMIT {
        return None;
    }
    answering_to(name).map(|table| asked(table.shared(), no_calls, no_reasoning))
}

/// What `format` reads of `text` whole. A route carries no prompt, and a table learns from the
/// prompt where a text begins, so the table names the prompt to replay for the text
/// ([`Format::unprompted`]).
fn read_whole(
    format: Arc<Format>,
    declared: Declared,
    text: &str,
) -> Result<ChatCompletionMessage, ParseError> {
    let prompt = format.unprompted(text);
    let mut engine = Engine::shared(format, declared);
    let mut events = Events::new();
    if !prompt.is_empty() {
        let replay = Input::Prompt {
            token_ids: &[],
            text: &prompt,
        };
        engine.feed(replay, &mut events)?;
    }
    let delta = Input::Delta {
        token_ids: &[],
        text,
        spans: &[],
    };
    engine.feed(delta, &mut events)?;
    let end = Input::End {
        finish: EngineFinish::Stop,
    };
    engine.feed(end, &mut events)?;
    Ok(adapt::chat::message(0, &events).message)
}

/// Helper to create error responses
fn error_response(status: StatusCode, message: &str) -> Response {
    (
        status,
        Json(serde_json::json!({
            "error": message,
            "success": false
        })),
    )
        .into_response()
}

/// Parse function calls from model output text
pub async fn parse_function_call(
    ctx: &Arc<AppContext>,
    req: &ParseFunctionCallRequest,
) -> Response {
    if let Some(format) = table_for(&req.tool_call_parser, &req.text, false, true) {
        // The table without its thought: the thought is left in the remaining text for the
        // reasoning route to read, with the markers `Format::without_reasoning` keeps.
        let declared = Declared::of(&req.tools);
        return match read_whole(format, declared, &req.text) {
            Ok(message) => {
                let tool_calls: Vec<serde_json::Value> = message
                    .tool_calls
                    .unwrap_or_default()
                    .into_iter()
                    .map(|call| {
                        serde_json::json!({
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments.unwrap_or_default(),
                            }
                        })
                    })
                    .collect();
                (
                    StatusCode::OK,
                    Json(serde_json::json!({
                        "remaining_text": message.content.unwrap_or_default(),
                        "tool_calls": tool_calls,
                        "success": true
                    })),
                )
                    .into_response()
            }
            Err(e) => {
                error!("Failed to parse function calls: {}", e);
                error_response(
                    StatusCode::BAD_REQUEST,
                    &format!("Failed to parse function calls: {e}"),
                )
            }
        };
    }

    let Some(factory) = &ctx.tool_parser_factory else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Tool parser factory not initialized",
        );
    };

    let Some(pooled_parser) = factory.registry().get_pooled_parser(&req.tool_call_parser) else {
        return error_response(
            StatusCode::BAD_REQUEST,
            &format!("Unknown tool parser: {}", req.tool_call_parser),
        );
    };

    let parser = pooled_parser.lock().await;
    match parser
        .parse_complete_with_tools(&req.text, &req.tools)
        .await
    {
        Ok((remaining_text, tool_calls)) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "remaining_text": remaining_text,
                "tool_calls": tool_calls,
                "success": true
            })),
        )
            .into_response(),
        Err(e) => {
            error!("Failed to parse function calls: {}", e);
            error_response(
                StatusCode::BAD_REQUEST,
                &format!("Failed to parse function calls: {e}"),
            )
        }
    }
}

/// Parse and separate reasoning from normal text
pub async fn parse_reasoning(ctx: &Arc<AppContext>, req: &SeparateReasoningRequest) -> Response {
    if let Some(format) = table_for(&req.reasoning_parser, &req.text, true, false) {
        // The table without its calls: a call is left in the normal text for the function-call
        // route to read next, with the markers `Format::without_calls` keeps.
        return match read_whole(format, Declared::default(), &req.text) {
            Ok(message) => (
                StatusCode::OK,
                Json(serde_json::json!({
                    "normal_text": message.content.unwrap_or_default(),
                    "reasoning_text": message.reasoning_content.unwrap_or_default(),
                    "success": true
                })),
            )
                .into_response(),
            Err(e) => {
                error!("Failed to separate reasoning: {}", e);
                error_response(
                    StatusCode::BAD_REQUEST,
                    &format!("Failed to separate reasoning: {e}"),
                )
            }
        };
    }

    let Some(factory) = &ctx.reasoning_parser_factory else {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Reasoning parser factory not initialized",
        );
    };

    // Fresh parser per request: non-streaming extraction keeps no state across
    // requests, so avoid serializing on the shared pooled mutex.
    let Some(mut parser) = factory.registry().create_parser(&req.reasoning_parser) else {
        return error_response(
            StatusCode::BAD_REQUEST,
            &format!("Unknown reasoning parser: {}", req.reasoning_parser),
        );
    };

    match parser.detect_and_parse_reasoning(&req.text) {
        Ok(result) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "normal_text": result.normal_text,
                "reasoning_text": result.reasoning_text,
                "success": true
            })),
        )
            .into_response(),
        Err(e) => {
            error!("Failed to separate reasoning: {}", e);
            error_response(
                StatusCode::BAD_REQUEST,
                &format!("Failed to separate reasoning: {e}"),
            )
        }
    }
}
