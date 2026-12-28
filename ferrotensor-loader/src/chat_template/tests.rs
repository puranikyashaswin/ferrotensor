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

#[test]
fn hostile_templates_hit_bounds_without_overflow_or_panic() {
    let render = |source: &str| ChatTemplate::parse(source)?.render(Value::None, None, Vec::new());

    // Deeply nested assignment target hits parser depth cap.
    let nested_target = format!("{{% set {}a{} = 1 %}}", "(".repeat(200), ")".repeat(200));
    assert!(render(&nested_target).is_err());

    // Mixed incomparable keys in a large list return an error cleanly without panicking.
    let mut mixed = String::from("{{ [");
    for i in 0..32 {
        if i > 0 {
            mixed.push_str(", ");
        }
        if i % 2 == 0 {
            mixed.push_str(&i.to_string());
        } else {
            mixed.push_str("\"a\"");
        }
    }
    mixed.push_str("] | sort }}");
    assert!(render(&mixed).is_err());

    // Nested large loops stop at the step budget.
    let spin = "{% for i in range(5000) %}{% for j in range(5000) %}{% endfor %}{% endfor %}";
    assert!(render(spin).is_err());

    // Exponential string growth via namespace hits the output limit before OOM.
    let bomb = "{% set ns = namespace(x='aaaaaaaa') %}{% for _ in range(40) %}{% set ns.x = ns.x + ns.x %}{% endfor %}{{ ns.x }}";
    assert!(render(bomb).is_err());

    // Deeply nested value built in a loop fails cleanly on ==, <, and tojson,
    // and truncates cleanly in repr without stack overflow.
    let deep_eq = "{% set ns = namespace(x=[]) %}{% for _ in range(100) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns.x == ns.x }}";
    assert!(render(deep_eq).is_err());
    let deep_cmp = "{% set a = namespace(x=[]) %}{% set b = namespace(x=[1]) %}{% for _ in range(100) %}{% set a.x = [a.x] %}{% set b.x = [b.x] %}{% endfor %}{{ a.x < b.x }}";
    assert!(render(deep_cmp).is_err());
    let deep_json = "{% set ns = namespace(x=[]) %}{% for _ in range(100) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns.x | tojson }}";
    assert!(render(deep_json).is_err());
    let deep_repr = "{% set ns = namespace(x=[]) %}{% for _ in range(100) %}{% set ns.x = [ns.x] %}{% endfor %}{{ ns.x }}";
    assert!(render(deep_repr).expect("bounded repr").contains("..."));

    // Truncated hex and unicode escapes are rejected.
    for bad in ["{{ '\\x4' }}", "{{ '\\u12' }}", "{{ '\\U0001' }}"] {
        assert!(ChatTemplate::parse(bad).is_err(), "{bad}");
    }

    // Long flat left-associative operator, boolean, conditional, comparison,
    // unary, filter, block filter, and postfix chains hit parser bounds cleanly
    // without overflowing the evaluator or Drop stack.
    let long_binary = format!("{{{{ 1{} }}}}", " + 1".repeat(5_000));
    assert!(render(&long_binary).is_err());
    let long_or = format!("{{{{ 0{} }}}}", " or 0".repeat(5_000));
    assert!(render(&long_or).is_err());
    let long_and = format!("{{{{ 1{} }}}}", " and 1".repeat(5_000));
    assert!(render(&long_and).is_err());
    let long_not = format!("{{{{ {}1 }}}}", "not ".repeat(5_000));
    assert!(render(&long_not).is_err());
    let long_if = format!("{{{{ 1{} }}}}", " if true".repeat(5_000));
    assert!(render(&long_if).is_err());
    let long_compare = format!("{{{{ 1{} }}}}", " == 1".repeat(5_000));
    assert!(render(&long_compare).is_err());
    let long_filter = format!("{{{{ 1{} }}}}", " | int".repeat(5_000));
    assert!(render(&long_filter).is_err());
    let long_block_filter = format!(
        "{{% filter int{} %}}1{{% endfilter %}}",
        " | int".repeat(5_000)
    );
    assert!(render(&long_block_filter).is_err());
    let long_postfix = format!("{{{{ x{} }}}}", ".a".repeat(5_000));
    assert!(render(&long_postfix).is_err());

    // Nested parenthesized operator chains also hit the tag-wide chain and
    // expression depth caps without stack overflow during parsing or Drop.
    let mut nested_chains = String::from("1");
    for _ in 0..20 {
        nested_chains = format!("({nested_chains}{})", " + 1".repeat(30));
    }
    assert!(render(&format!("{{{{ {nested_chains} }}}}")).is_err());

    let mut deep_nested_chains = String::from("1");
    for _ in 0..29 {
        deep_nested_chains = format!("({deep_nested_chains}{})", " + 1".repeat(256));
    }
    let deep_tpl = format!("{{{{ {deep_nested_chains} }}}}");
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(move || {
            assert!(ChatTemplate::parse(&deep_tpl).is_err());
        })
        .expect("spawn 2 MiB stack thread")
        .join()
        .expect("2 MiB stack parse and drop must not overflow");

    // i64::MIN with divisor -1 must not panic under overflow checks.
    assert_eq!(
        render("{{ (-9223372036854775807 - 1) is divisibleby(-1) }}")
            .expect("i64::MIN divisibleby -1"),
        "True"
    );
    assert_eq!(
        render("{{ (-9223372036854775807 - 1) is even }}").expect("i64::MIN even"),
        "True"
    );
    assert_eq!(
        render("{{ (-9223372036854775807 - 1) is odd }}").expect("i64::MIN odd"),
        "False"
    );
    assert!(render("{{ (-9223372036854775807 - 1) is divisibleby(0) }}").is_err());
}

#[test]
fn jinja_file_overrides_tokenizer_config_tool_use_template() {
    let cfg = r#"{"chat_template": [{"name": "default", "template": "d"}, {"name": "tool_use", "template": "t"}]}"#;
    let (template, _) = ChatTemplate::from_texts(Some("override"), Some(cfg), None)
        .expect("parse")
        .expect("present");
    let rendered = template
        .render(
            Value::list(Vec::new()),
            Some(Value::list(Vec::new())),
            Vec::new(),
        )
        .expect("render");
    assert_eq!(rendered, "override");
}
