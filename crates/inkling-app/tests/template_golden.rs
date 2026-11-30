use inkling_app::template::{ChatTemplate, InklingChat};
use minijinja::{
    Environment, Error, ErrorKind, Value as JinjaValue, context,
    value::{Kwargs, Serde},
};
use serde_json::{Value, json};

const TEMPLATE: &str = include_str!("../../../tests/golden/chat_template.jinja");

fn oracle() -> Environment<'static> {
    let mut env = Environment::new();
    // The HF generation block annotates spans without changing rendered bytes.
    // MiniJinja has no such tag, but a whitespace-trimming comment is equivalent here.
    let source = TEMPLATE
        .replace("{%- generation -%}", "{#- generation -#}")
        .replace("{%- endgeneration -%}", "{#- endgeneration -#}");
    env.add_template_owned("inkling", source).unwrap();
    // MiniJinja's built-in filter only supports indent. Supply llama.cpp's
    // sort_keys/compact-separator options and UTF-8 JSON behavior to the oracle.
    env.add_filter(
        "tojson",
        |value: JinjaValue, args: Kwargs| -> Result<JinjaValue, Error> {
            let sorted = args.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
            let separators = args.get::<Option<Vec<String>>>("separators")?;
            assert!(separators.is_none_or(|s| s == [",", ":"]));
            args.assert_all_used()?;
            let mut value = serde_json::to_value(value).unwrap();
            if sorted {
                value.sort_all_objects();
            }
            Ok(JinjaValue::from_safe_string(
                serde_json::to_string(&value).unwrap(),
            ))
        },
    );
    env.add_function(
        "raise_exception",
        |message: String| -> Result<String, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, message))
        },
    );
    env
}

fn compare(
    env: &Environment<'_>,
    name: &str,
    messages: Value,
    tools: Value,
    effort: Option<Value>,
) {
    let expected = env.get_template("inkling").unwrap().render(context! {
        messages => Serde(&messages), tools => Serde(&tools), reasoning_effort => Serde(&effort),
        add_generation_prompt => true,
    });
    let renderer = InklingChat;
    let actual = renderer.render(
        messages.as_array().unwrap(),
        tools.as_array().unwrap(),
        effort.as_ref(),
    );
    match (expected, actual) {
        (Ok(expected), Ok(actual)) => {
            assert_eq!(actual + renderer.generation_prompt(), expected, "{name}");
        }
        (Err(expected), Err(actual)) => {
            assert_eq!(actual.to_string(), expected.detail().unwrap(), "{name}");
        }
        (expected, actual) => panic!("{name}: MiniJinja {expected:?}, Rust {actual:?}"),
    }
}

#[test]
fn renders_like_minijinja() {
    let env = oracle();
    let messages = json!([{"role":"user","content":"hello\n世界 🌲"}]);
    for effort in [
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
        "  medium  ",
    ] {
        compare(
            &env,
            effort,
            messages.clone(),
            json!([]),
            Some(json!(effort)),
        );
    }
    let empty = json!([]);
    for (name, effort) in [
        ("default", None),
        ("null", Some(Value::Null)),
        ("numeric zero", Some(json!(0.0))),
        ("numeric interior", Some(json!(0.12345))),
        ("numeric upper", Some(json!(0.99))),
        ("unknown effort", Some(json!("very high"))),
        ("out of range", Some(json!(1.0))),
    ] {
        compare(&env, name, messages.clone(), empty.clone(), effort);
    }
    compare(&env, "empty history", json!([]), empty.clone(), None);
    compare(
        &env,
        "system only",
        json!([{"role":"system","name":"ignored","content":"Use metric units."}]),
        empty.clone(),
        None,
    );
    compare(
        &env,
        "system and assistant with reasoning and empty text",
        json!([
            {"role":"system","content":"policy"},
            {"role":"user","name":"ignored","content":""},
            {"role":"assistant","name":"helper","reasoning_content":"considered","content":""},
            {"role":"assistant","content":""},
            {"role":"user","content":"follow-up"}
        ]),
        empty.clone(),
        None,
    );
    compare(
        &env,
        "structured multimodal content",
        json!([
            {"role":"user","content":["start", {"type":"text","text":"next"}, {"type":"input_text","text":"input"},
                                     {"text":"fallback"}, {"type":"text","text":42}, {"type":"image"},
                                     {"type":"input_image"}, {"type":"image_url"}]},
            {"role":"tool","name":"camera","content":[{"type":"image"}]},
        ]),
        empty.clone(),
        None,
    );
    let tools = json!([
        {"type":"function","function":{"name":"lookup","description":"<Search> 東京 & \"quote\"",
                                      "parameters":{"z":9,"a":{"title":"term","properties":{"b":true,"a":null}}}}},
        {"name":"other","type":"","description":null,"parameters":{}},
    ]);
    compare(
        &env,
        "tool declarations, calls, and results",
        json!([
            {"role":"system","content":"Use tools"},
            {"role":"user","content":"Look it up"},
            {"role":"assistant","reasoning_content":"Need lookup.","tool_calls":[
                {"id":"call_1","function":{"name":"lookup","arguments":{"z":[1,2],"A":{"z":1,"a":"ä<f>"},"q":"東京"}}},
                {"id":"call_2","function":{"name":"other"}}]},
            {"role":"tool","tool_call_id":"call_1","content":"result"},
            {"role":"tool","name":"override","tool_call_id":"call_2","content":"another"},
            {"role":"tool","tool_call_id":"missing","content":"unresolved"},
            {"role":"assistant","name":"lookup","content":"ack","tool_calls":[
                {"function":{"name":"lookup","arguments":{}}}]},
        ]),
        tools,
        None,
    );
    compare(
        &env,
        "invalid image role",
        json!([
            {"role":"assistant","content":[{"type":"image"}]}
        ]),
        empty.clone(),
        None,
    );
    compare(
        &env,
        "audio rejected",
        json!([
            {"role":"user","content":[{"type":"audio_url"}]}
        ]),
        empty.clone(),
        None,
    );
    compare(
        &env,
        "unknown role",
        json!([{"role":"developer","content":"text"}]),
        empty.clone(),
        None,
    );
    compare(
        &env,
        "arguments must be parsed",
        json!([
            {"role":"assistant","tool_calls":[{"function":{"name":"x","arguments":"{\"key\":1}"}}]}
        ]),
        empty.clone(),
        None,
    );
    compare(
        &env,
        "assistant tool name mismatch",
        json!([
            {"role":"assistant","name":"x","tool_calls":[{"function":{"name":"y"}}]}
        ]),
        empty,
        None,
    );
}
