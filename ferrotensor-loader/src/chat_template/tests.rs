use super::*;
use serde::Deserialize;

/// Runs of templates by Jinja2 with the same variables (see
/// `scripts/chat_template_reference.py`).
#[derive(Deserialize)]
struct Group {
    variables: Value,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    template: String,
    /// What Jinja2 printed, or none when it raised an error.
    expected: Option<String>,
}

/// 22 December 2026, 13:45:07 UTC, a Tuesday.
const NOW: u64 = 1_797_947_107;

fn check(path: &Path) {
    let text = std::fs::read_to_string(path).expect("the cases");
    let groups: Vec<Group> = serde_json::from_str(&text).expect("the cases are JSON");
    let (mut count, mut wrong) = (0, Vec::new());
    for group in &groups {
        let Value::Dict(pairs) = &group.variables else {
            panic!("the variables are no object");
        };
        let variables: Vec<(String, Value)> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.clone()))
            .collect();
        for case in &group.cases {
            count += 1;
            let got = parse::parse(&case.template).and_then(|body| run(&body, &variables, NOW));
            match (&case.expected, got) {
                (Some(want), Ok(got)) if *want == got => {}
                (None, Err(_)) => {}
                (want, got) => {
                    wrong.push(format!("{}\n  want {want:?}\n  got  {got:?}", case.name));
                }
            }
        }
    }
    assert!(count > 0, "{} has no cases", path.display());
    let list = wrong.join("\n");
    assert!(wrong.is_empty(), "{} of {count}:\n{list}", wrong.len());
    println!("{}: {count} cases", path.display());
}

#[test]
fn templates_print_what_jinja2_prints() {
    check(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/chat_templates.json"));
}

/// The released templates of models, rendered by Jinja2 into files of cases:
/// `FERROTENSOR_CHAT_TEMPLATE_CASES` names the files, with colons between them; without
/// it the test is skipped.
#[test]
#[ignore = "needs files of cases made from released templates"]
fn released_templates_print_what_jinja2_prints() {
    let files = std::env::var("FERROTENSOR_CHAT_TEMPLATE_CASES").unwrap_or_default();
    for file in files.split(':').filter(|file| !file.is_empty()) {
        check(Path::new(file));
    }
}

#[test]
fn deep_nesting_is_an_error_and_not_an_overflow() {
    let print = |source: &str| ChatTemplate::parse(source)?.render(Value::None, None, Vec::new());
    let brackets = |n: usize| format!("{{{{ {}1{} }}}}", "(".repeat(n), ")".repeat(n));
    assert_eq!(print(&brackets(20)).as_deref(), Ok("1"));
    let blocks = |n: usize| {
        let (open, close) = ("{% if true %}".repeat(n), "{% endif %}".repeat(n));
        format!("{open}x{close}")
    };
    assert_eq!(print(&blocks(20)).as_deref(), Ok("x"));
    // The deepest template that is read also runs, on the 2 MB stack of a test's thread.
    for source in [&brackets as &dyn Fn(usize) -> String, &blocks] {
        let deepest = (1..200).rev().find(|&n| print(&source(n)).is_ok());
        assert!(
            deepest.is_some_and(|n| (20..100).contains(&n)),
            "{deepest:?}"
        );
        assert!(print(&source(100_000)).is_err());
    }
}

#[test]
fn a_model_directory_gives_its_template_and_its_special_tokens() {
    let dir =
        std::env::temp_dir().join(format!("ferrotensor-chat-template-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a directory");
    let write = |name: &str, text: &str| std::fs::write(dir.join(name), text).expect("a file");
    let print = |tools: Option<Value>| {
        let template = ChatTemplate::from_dir(&dir).expect("a template that is read");
        template.map(|t| t.render(Value::list(Vec::new()), tools, Vec::new()))
    };
    assert_eq!(print(None), None);
    let tokens = r#""bos_token": {"content": "<s>"}, "eos_token": "</s>", "add_bos_token": true"#;
    write(
        "tokenizer_config.json",
        &format!(
            r#"{{{tokens}, "chat_template": [{{"name": "default", "template": "{{{{ bos_token }}}}a{{{{ eos_token }}}}"}},
                {{"name": "tool_use", "template": "{{{{ bos_token }}}}t"}}]}}"#
        ),
    );
    assert_eq!(print(None), Some(Ok("<s>a</s>".into())));
    assert_eq!(
        print(Some(Value::list(Vec::new()))),
        Some(Ok("<s>t".into()))
    );
    write(
        "tokenizer_config.json",
        &format!(r#"{{{tokens}, "chat_template": "one"}}"#),
    );
    assert_eq!(print(None), Some(Ok("one".into())));
    // The file of its own goes first.
    write(
        "chat_template.jinja",
        "{{ bos_token }}{{ add_bos_token }}|\n",
    );
    assert_eq!(print(None), Some(Ok("<s>|".into())));
    write("chat_template.jinja", "{% if %}");
    let broken = ChatTemplate::from_dir(&dir).expect_err("a broken template");
    assert!(broken.to_string().contains("line 1"), "{broken}");
    std::fs::remove_dir_all(&dir).expect("the directory goes");
}
