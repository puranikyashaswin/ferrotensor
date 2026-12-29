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
/// `FERROTENSOR_CHAT_TEMPLATE_CASES` names the files (separated by the
/// platform path separator, `:` on Unix and `;` on Windows); without it the
/// test fails when `FERROTENSOR_REQUIRE_FIXTURES=1` and prints a skip line
/// otherwise.
#[test]
#[ignore = "needs files of cases made from released templates"]
fn released_templates_print_what_jinja2_prints() {
    let files = std::env::var_os("FERROTENSOR_CHAT_TEMPLATE_CASES").unwrap_or_default();
    let paths: Vec<_> = std::env::split_paths(&files)
        .filter(|file| !file.as_os_str().is_empty())
        .collect();
    if paths.is_empty() {
        assert!(
            std::env::var("FERROTENSOR_REQUIRE_FIXTURES")
                .ok()
                .as_deref()
                != Some("1"),
            "FERROTENSOR_CHAT_TEMPLATE_CASES is required when FERROTENSOR_REQUIRE_FIXTURES=1"
        );
        eprintln!("skipped: FERROTENSOR_CHAT_TEMPLATE_CASES is not set");
        return;
    }
    for file in paths {
        check(&file);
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
    let postfix_err = ChatTemplate::parse(&long_postfix).expect_err("long postfix chain");
    assert!(
        postfix_err
            .to_string()
            .contains("an operator chain is too long"),
        "{postfix_err}"
    );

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

fn render_template(source: &str) -> Result<String, TemplateError> {
    ChatTemplate::parse(source)?.render(Value::list(Vec::new()), None, Vec::new())
}

#[test]
fn loop_built_nesting_and_deep_drop_do_not_overflow_2mb_stack() {
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let nested = "{% set ns = namespace(x=0) %}{% for _ in range(500) %}{% for _ in range(400) %}{% set ns.x = [ns.x] %}{% endfor %}{% endfor %}{{ ns.x }}";
            let err = render_template(nested).expect_err("loop nesting must be refused");
            assert!(err.to_string().contains("nests too deeply"), "{err}");

            let nested_ns = "{% set outer = namespace(v=namespace(x=0)) %}{% for _ in range(400) %}{% set outer.v = namespace(x=outer.v) %}{% endfor %}{{ outer.v }}";
            let err = render_template(nested_ns).expect_err("namespace nesting must be refused");
            assert!(err.to_string().contains("nests too deeply"), "{err}");

            let bottom_up = "{% set root = namespace(next=0) %}{% set box = namespace(tail=root) %}{% for _ in range(400) %}{% set cur = box.tail %}{% set child = namespace(next=0) %}{% set cur.next = [child] %}{% set box.tail = child %}{% endfor %}{{ root }}";
            let err =
                render_template(bottom_up).expect_err("bottom-up namespace chain must be refused");
            assert!(err.to_string().contains("nests too deeply"), "{err}");

            let cycle = "{% set ns = namespace() %}{% set ns.self = ns %}ok";
            let err = render_template(cycle).expect_err("namespace cycle must be refused");
            assert!(err.to_string().contains("nests too deeply"), "{err}");

            let method_cycle = "{% set ns = namespace() %}{% set ns.self = {'k': ns}.get %}ok";
            let err = render_template(method_cycle)
                .expect_err("method-wrapped namespace cycle must be refused");
            assert!(err.to_string().contains("nests too deeply"), "{err}");

            let method_nest = "{% set ns = namespace(x=0) %}{% for _ in range(400) %}{% set ns.x = [ns.x].count %}{% endfor %}ok";
            let err = render_template(method_nest)
                .expect_err("method-wrapped nesting must be refused");
            assert!(err.to_string().contains("nests too deeply"), "{err}");

            // Even a deeply nested Value built directly in Rust formats and drops iteratively,
            // including when live Weak handles prevent Arc::get_mut from succeeding.
            let mut deep = Value::Int(0);
            let mut weaks = Vec::with_capacity(200_000);
            for _ in 0..200_000 {
                deep = Value::list(vec![deep]);
                if let Value::List(ref arc) = deep {
                    weaks.push(Arc::downgrade(arc));
                }
            }
            assert!(!format!("{deep:?}").is_empty());
            drop(deep);
            assert!(weaks.iter().all(|w| w.strong_count() == 0));
            drop(weaks);
        })
        .expect("spawn 2 MiB thread")
        .join()
        .expect("2 MiB thread must not overflow stack");
}

#[test]
fn recursive_map_filter_and_many_call_args_do_not_overflow_2mb_stack() {
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let deep_map = format!("{{{{ 'a' | map({}) }}}}", vec!["'map'"; 100].join(", "));
            let err = render_template(&deep_map).expect_err("recursive map must be refused");
            assert!(err.to_string().contains("filters nest too deeply"), "{err}");

            let many_args = format!("{{{{ 'a' | map({}) }}}}", vec!["'map'"; 20_000].join(", "));
            let err = ChatTemplate::parse(&many_args).expect_err("20,000 args must be refused");
            assert!(err.to_string().contains("too many arguments"), "{err}");
        })
        .expect("spawn 2 MiB thread")
        .join()
        .expect("2 MiB thread must not overflow stack");
}

#[test]
fn huge_string_iteration_join_filter_and_tojson_indent_stay_bounded() {
    let huge_iter = "{% for c in 'a' * 268435456 %}{{ c }}{% endfor %}";
    let err = render_template(huge_iter).expect_err("iterating 256 MiB string must fail");
    assert!(err.to_string().contains("too long"), "{err}");

    let huge_join = "{% set big = 'a' * 1000000 %}{% set ns = namespace(xs=[]) %}{% for _ in range(300) %}{% set ns.xs = ns.xs + [big] %}{% endfor %}{{ ns.xs | join(',') }}";
    let err = render_template(huge_join).expect_err("oversized join must fail");
    assert!(err.to_string().contains("a text is too long"), "{err}");

    let ok_indent = "{{ {'a': 1} | tojson(indent=' ' * 64) }}";
    assert!(render_template(ok_indent).is_ok());
    let bad_indent = "{{ {'a': 1} | tojson(indent=' ' * 65) }}";
    let err = render_template(bad_indent).expect_err("oversized string indent must fail");
    assert!(
        err.to_string().contains("tojson indent is too long"),
        "{err}"
    );

    let big_sep = "{{ [1, 2] | tojson(separators=('a' * 65, ':')) }}";
    let err = render_template(big_sep).expect_err("oversized tojson separator must fail");
    assert!(err.to_string().contains("too long"), "{err}");

    let non_str_sep = "{{ [1, 2] | tojson(separators=[['a' * 268435456], ':']) }}";
    let err = render_template(non_str_sep).expect_err("non-string tojson separator must fail");
    assert!(err.to_string().contains("takes a string"), "{err}");

    let big_slice = "{{ ('a' * 268435456)[:] }}";
    let err = render_template(big_slice).expect_err("slicing 256 MiB string must fail");
    assert!(err.to_string().contains("too long"), "{err}");

    let big_split = "{{ ('a ' * 2000000).split() }}";
    let err = render_template(big_split).expect_err("splitting >1M words must fail");
    assert!(err.to_string().contains("too long"), "{err}");

    let big_escape = "{{ ('&' * 100000000) | escape }}";
    let err = render_template(big_escape).expect_err("escaping >256 MiB expansion must fail");
    assert!(err.to_string().contains("too long"), "{err}");
}

#[test]
fn broken_tool_use_entry_keeps_valid_default_template() {
    let cfg = r#"{"chat_template": [{"name": "default", "template": "ok:{{ messages[0].content }}"}, {"name": "tool_use", "template": "{{ unclosed"}]}"#;
    let (template, source) = ChatTemplate::from_texts(None, Some(cfg), None)
        .expect("valid default must survive broken tool_use")
        .expect("present");
    assert_eq!(source, "ok:{{ messages[0].content }}");
    let msgs = Value::list(vec![Value::dict([
        ("role", Value::str("user")),
        ("content", Value::str("hi")),
    ])]);
    assert_eq!(
        template.render(msgs, None, Vec::new()).expect("render"),
        "ok:hi"
    );
}

#[test]
fn many_namespaces_stay_cheap_and_shared_ones_are_still_checked() {
    let many = "{% set o = namespace(v=0) %}{% for _ in range(20000) %}{% set o.v = namespace(x=1) %}{% endfor %}ok";
    let start = std::time::Instant::now();
    assert_eq!(render_template(many).expect("render"), "ok");
    assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());

    // With a second name on `o` the walk has to run, and counts as steps.
    let shared = "{% set o = namespace(v=0) %}{% set p = o %}{% for _ in range(20000) %}{% set o.v = namespace(x=1) %}{% endfor %}ok";
    let err = render_template(shared).expect_err("the walks must count as steps");
    assert!(err.to_string().contains("too many steps"), "{err}");

    // A namespace inside another one, reached by a second name.
    let cycle = "{% set a = namespace(v=0) %}{% set b = namespace(v=a) %}{% set a.v = [b] %}ok";
    let err = render_template(cycle).expect_err("a cycle through a second namespace");
    assert!(err.to_string().contains("nests too deeply"), "{err}");
}

#[test]
fn normal_long_conversations_and_lookups_complete() {
    let make_messages = |n: usize| {
        Value::list(
            (0..n)
                .map(|i| {
                    let role = match i % 4 {
                        0 => "user",
                        1 | 3 => "assistant",
                        _ => "tool",
                    };
                    let mut pairs = vec![
                        ("role", Value::from(role)),
                        (
                            "content",
                            Value::from(format!("{i} some words of a normal message").as_str()),
                        ),
                    ];
                    if i % 4 == 1 {
                        pairs.push(("tool_calls", Value::list(vec![Value::Int(1)])));
                    }
                    Value::dict(pairs)
                })
                .collect(),
        )
    };

    // Looking up the last user message inside the message loop (1,000 and 3,000 messages).
    let last_user = "{% for m in messages %}{% set u = messages | selectattr('role', 'equalto', 'user') | list | last %}{% if m.content == u.content %}[{{ m.content }}]{% endif %}{% endfor %}";
    let tpl = ChatTemplate::parse(last_user).expect("parse last_user");
    let out_1k = tpl
        .render(make_messages(1000), None, Vec::new())
        .expect("1,000 messages last-user lookup");
    assert_eq!(out_1k, "[996 some words of a normal message]");
    let out_3k = tpl
        .render(make_messages(3000), None, Vec::new())
        .expect("3,000 messages last-user lookup");
    assert_eq!(out_3k, "[2996 some words of a normal message]");

    // Aliased list append under a second name (5,000 messages) plus immutability.
    let aliased_list = "{% set ns = namespace(l=[]) %}{% set keep = ns %}{% for i in range(5000) %}{% set old = ns.l %}{% set ns.l = ns.l + [{'role': 'user', 'content': 'x'*200}] %}{% endfor %}{{ ns.l|length }} {{ old|length }}";
    assert_eq!(
        render_template(aliased_list).expect("aliased 5,000-message list"),
        "5000 0"
    );
    let immutable = "{% set ns = namespace(l=[1]) %}{% set old = ns.l %}{% set ns.l = ns.l + [2] %}{% set t = 'ab' %}{% set u = t %}{% set t = t ~ 'c' %}{{ old|length }},{{ ns.l|length }},{{ u }},{{ t }}";
    assert_eq!(
        render_template(immutable).expect("immutability"),
        "1,2,ab,abc"
    );

    // Agent lookahead loop at 1,201 messages.
    let lookahead = "{% for m in messages %}{% if m.role == 'assistant' and 'tool_calls' in m %}{% set f = namespace(found=false) %}{% for fut in messages[loop.index:] %}{% if fut.role == 'assistant' and 'tool_calls' not in fut %}{% set f.found = true %}{% endif %}{% endfor %}{% if f.found %}+{% endif %}{% endif %}{% endfor %}";
    let out_agent = ChatTemplate::parse(lookahead)
        .expect("parse lookahead")
        .render(make_messages(1201), None, Vec::new())
        .expect("1,201-message agent lookahead");
    assert_eq!(out_agent.len(), 300);

    // Stepwise string building (1 MB ~ and 4 MB +) and ~1M-token (4 MB) conversation.
    let concat_1mb = "{% set ns = namespace(t='') %}{% for _ in range(1000) %}{% set ns.t = ns.t ~ 'a'*1024 %}{% endfor %}{{ ns.t|length }}";
    assert_eq!(render_template(concat_1mb).expect("1 MB ~"), "1024000");
    let add_4mb = "{% set ns = namespace(t='') %}{% for _ in range(2000) %}{% set ns.t = ns.t + 'a'*2048 %}{% endfor %}{{ ns.t|length }}";
    assert_eq!(render_template(add_4mb).expect("4 MB +"), "4096000");
    let big_body = "word ".repeat(200_000);
    let long_conv = Value::list(
        (0..4)
            .map(|i| {
                Value::dict([
                    (
                        "role",
                        Value::from(if i % 2 == 0 { "user" } else { "assistant" }),
                    ),
                    ("content", Value::from(big_body.as_str())),
                ])
            })
            .collect(),
    );
    let rendered =
        ChatTemplate::parse("{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}")
            .expect("parse conv")
            .render(long_conv, None, Vec::new())
            .expect("4 MB conversation");
    assert!(rendered.len() > 4_000_000);
}

#[test]
fn hostile_memory_and_copy_attacks_are_stopped() {
    // 100,000 references to one 10 MB string sorted (lowercased sort keys tracked).
    let sort_lower =
        "{{ range(100000) | map(attribute='x', default='a' * 10000000) | sort | length }}";
    let err = render_template(sort_lower).expect_err("sort key copies must hit memory budget");
    assert!(err.to_string().contains("too much memory"), "{err}");

    // Case-sensitive sort over distinct long strings charges string byte comparisons.
    let sort_cased = "{% set a = 'a' * 20000000 %}{% set b = 'a' * 19999999 + 'b' %}{% set xs = range(5000) | map(attribute='x', default=a) | list %}{% set ys = range(5000) | map(attribute='x', default=b) | list %}{{ (xs + ys) | sort(case_sensitive=true) | length }}";
    let err = render_template(sort_cased).expect_err("long string sort must charge byte compares");
    assert!(err.to_string().contains("too many steps"), "{err}");

    // Identical Arc<str> references sort quickly via pointer equality.
    let sort_shared =
        "{{ range(5000) | map(attribute='x', default='a' * 20000000) | sort(case_sensitive=true) | length }}";
    assert_eq!(
        render_template(sort_shared).expect("shared string sort"),
        "5000"
    );

    // 100 MB dict key repeated 200 times (dict keys tracked).
    let big_keys = "{% set n = namespace(x=[]) %}{% set b = 'a'*100000000 %}{% for _ in range(200) %}{% set n.x = n.x + [{b: 1}] %}{% endfor %}ok";
    let err = render_template(big_keys).expect_err("dict key copies must hit memory budget");
    assert!(err.to_string().contains("too much memory"), "{err}");

    // strip over 100M characters uses a bitset instead of linear scan.
    let big_strip = "{{ ('a' * 1000000).strip('b' * 100000000 + 'a') }}";
    let start = std::time::Instant::now();
    assert_eq!(render_template(big_strip).expect("bitset strip"), "");
    assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());

    // first of a 1M list 100,000 times stops at the work budget.
    let repeat_first = "{% set l = ('a' * 1000000)|list %}{% for _ in range(100000) %}{% set x = l|first %}{% endfor %}ok";
    let err = render_template(repeat_first).expect_err("repeated large filter calls must stop");
    assert!(err.to_string().contains("too many steps"), "{err}");

    // reverse + join of a 1M list 1,000 times stops at the work budget.
    let repeat_rev_join = "{% set l = ('a' * 1000000)|list %}{% for _ in range(1000) %}{% set x = l|reverse|join %}{% endfor %}ok";
    let err = render_template(repeat_rev_join).expect_err("repeated reverse+join must stop");
    assert!(err.to_string().contains("too many steps"), "{err}");

    // Child strings allocated by partition/split count against live memory.
    for expr in ["s.partition('x')", "s.split('x')", "s.splitlines()"] {
        let tpl = format!(
            "{{% set s = 'a' * 100000000 %}}{{% set n = namespace(xs=[]) %}}{{% for _ in range(10) %}}{{% set n.xs = n.xs + [{expr}] %}}{{% endfor %}}ok"
        );
        let err = render_template(&tpl).expect_err("retained split/partition strings must stop");
        assert!(err.to_string().contains("too much memory"), "{expr}: {err}");
    }

    // Retained join results count against live memory; discarded namespaces drop immediately.
    let retained_join = "{% set s = 'a' * 100000000 %}{% set n = namespace(xs=[]) %}{% for _ in range(10) %}{% set n.xs = n.xs + [[s, 'b'] | join] %}{% endfor %}ok";
    let err = render_template(retained_join).expect_err("retained joined strings must hit memory");
    assert!(err.to_string().contains("too much memory"), "{err}");

    let discarded_ns =
        "{% for _ in range(10) %}{% set n = namespace(t='a' * 50000000) %}{% endfor %}ok";
    assert_eq!(
        render_template(discarded_ns).expect("discarded namespaces free memory via Weak"),
        "ok"
    );

    // Streaming indent and strftime_now enforce output and work bounds.
    let huge_indent = "{{ ('\\n' * 50000000) | indent }}";
    let err = render_template(huge_indent).expect_err("50M-line indent must stop");
    assert!(err.to_string().contains("too many steps"), "{err}");

    let huge_strftime = "{{ strftime_now('%B' * 50000000) }}";
    let err = render_template(huge_strftime).expect_err("expanding strftime_now must stop");
    assert!(
        err.to_string().contains("too long") || err.to_string().contains("too much memory"),
        "{err}"
    );

    // String end indexing (s[0], s[-1]) stays O(1); deep offset indexing charges scan distance.
    let end_idx = "{% set s = 'a' * 10000000 %}{% for _ in range(50000) %}{% set x = s[0] %}{% set y = s[-1] %}{% endfor %}ok";
    let start = std::time::Instant::now();
    assert_eq!(render_template(end_idx).expect("end indexing"), "ok");
    assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());

    let deep_idx =
        "{% set s = 'a' * 10000000 %}{% for _ in range(50000) %}{% set x = s[5000000] %}{% endfor %}ok";
    let err = render_template(deep_idx).expect_err("deep string indexing scan must stop");
    assert!(err.to_string().contains("too many steps"), "{err}");

    // map(attribute=...) resolves path once, short-circuits on undefined, and checks DAG bounds.
    let long_path = "{{ range(100000) | map(attribute='.' * 500000) | length }}";
    let start = std::time::Instant::now();
    assert_eq!(
        render_template(long_path).expect("long dotted path"),
        "100000"
    );
    assert!(start.elapsed().as_secs() < 5, "{:?}", start.elapsed());

    let huge_path = "{{ [1] | map(attribute='.' * 200000000) | length }}";
    let err = render_template(huge_path).expect_err("oversized attribute path must fail");
    assert!(err.to_string().contains("too long"), "{err}");

    let dag_path = "{% set n = namespace(x=[0]) %}{% for _ in range(24) %}{% set n.x = [n.x, n.x] %}{% endfor %}{{ range(10) | map(attribute=n.x) | length }}";
    let err = render_template(dag_path).expect_err("exponential DAG path must stop");
    assert!(err.to_string().contains("too many steps"), "{err}");

    // Dict equality, dict.get, and repeated dict(...) merges over long keys charge work.
    let dict_eq = "{% set k1 = 'a' * 10000000 %}{% set k2 = 'a' * 9999999 + 'b' %}{% set d1 = {k1: 1, k2: 2} %}{% set d2 = {k2: 2, k1: 1} %}{% for _ in range(5000) %}{% set eq = d1 == d2 %}{% endfor %}ok";
    let err = render_template(dict_eq).expect_err("large dict equality must charge work");
    assert!(err.to_string().contains("too many steps"), "{err}");

    let dict_get = "{% set k1 = 'a' * 10000000 %}{% set k2 = 'a' * 9999999 + 'b' %}{% set d = {k1: 1} %}{% for _ in range(5000) %}{% set v = d.get(k2) %}{% endfor %}ok";
    let err = render_template(dict_get).expect_err("dict.get with long keys must charge work");
    assert!(err.to_string().contains("too many steps"), "{err}");

    let dict_merge = "{% set n = namespace(d={}) %}{% for i in range(6000) %}{% set n.d = dict(n.d, {'k' ~ i: i}) %}{% endfor %}ok";
    let err = render_template(dict_merge).expect_err("quadratic dict merge must hit work budget");
    assert!(err.to_string().contains("too many steps"), "{err}");

    let dict_long_upsert = "{% set k1 = 'a' * 10000000 %}{% set k2 = 'a' * 9999999 + 'b' %}{% set d1 = {k1: 1} %}{% set d2 = {k2: 2} %}{% for _ in range(5000) %}{% set m = dict(d1, d2) %}{% endfor %}ok";
    let err = render_template(dict_long_upsert)
        .expect_err("dict merge over distinct long keys must charge work");
    assert!(err.to_string().contains("too many steps"), "{err}");
}

#[test]
fn hostile_recursion_dag_comparison_and_alias_nesting_are_stopped() {
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            // Recursive macro inside a long expression stops without overflowing 2 MiB.
            let adds = " + 1".repeat(250);
            let stack_macro = format!("{{% macro m() %}}{{{{ m(){adds} }}}}{{% endmacro %}}{{{{ m() }}}}");
            let err = render_template(&stack_macro).expect_err("deep macro expr must stop");
            assert!(err.to_string().contains("too deeply"), "{err}");

            // Exponential DAG comparisons and rendering stop at the work budget.
            let dbl = "{% set n = namespace(x=[0]) %}{% for _ in range(24) %}{% set n.x = [n.x, n.x] %}{% endfor %}";
            for suffix in [
                "{{ n.x == n.x }}",
                "{{ n.x in [n.x] }}",
                "{{ n.x < n.x }}",
                "{{ n.x | string | length }}",
                "{{ n.x | tojson | length }}",
            ] {
                let err = render_template(&format!("{dbl}{suffix}"))
                    .expect_err("exponential DAG operation must stop");
                assert!(err.to_string().contains("too many steps"), "{suffix}: {err}");
            }

            // Unclean list containing a namespace charges every visit during nesting walks.
            let ns_list = "{% set a = namespace(v=0) %}{% set p = a %}{% set l = [a] + range(90000)|list %}{% for _ in range(5000) %}{% set a.v = [0] %}{% endfor %}ok";
            let err = render_template(ns_list).expect_err("namespace list walk must count work");
            assert!(err.to_string().contains("too many steps"), "{err}");

            // Enclosing namespace, plain variable, or outer `with` scope nesting past MAX_NESTING is refused.
            let via_ns = "{% set a = namespace(v=0) %}{% set b = namespace(v=a) %}{% for _ in range(255) %}{% set a.v = [a.v] %}{% endfor %}ok";
            let err = render_template(via_ns).expect_err("enclosing namespace overflow must fail");
            assert!(err.to_string().contains("nests too deeply"), "{err}");

            let via_var = format!(
                "{{% set a = namespace(v=0) %}}{{% set b = {}a{} %}}{{% for _ in range(255) %}}{{% set a.v = [a.v] %}}{{% endfor %}}ok",
                "[".repeat(20),
                "]".repeat(20)
            );
            let err = render_template(&via_var).expect_err("enclosing variable overflow must fail");
            assert!(err.to_string().contains("nests too deeply"), "{err}");

            let via_macro_with = format!(
                "{{% macro grow(a) %}}{{% for _ in range(250) %}}{{% set a.v = [a.v] %}}{{% endfor %}}{{% endmacro %}}{{% set a = namespace(v=0) %}}{{% with b = {}a{} %}}{{{{ grow(a) }}}}{{% endwith %}}ok",
                "[".repeat(20),
                "]".repeat(20)
            );
            let err = render_template(&via_macro_with)
                .expect_err("outer with-scope alias overflow via macro must fail");
            assert!(err.to_string().contains("nests too deeply"), "{err}");

            // repr_str overflow returns an error instead of truncating silently.
            let big_repr = "{{ ['\\'' * 150000000] }}";
            let err = render_template(big_repr).expect_err("oversized repr must fail");
            assert!(
                err.to_string().contains("too long") || err.to_string().contains("too much memory"),
                "{err}"
            );
        })
        .expect("spawn 2 MiB thread")
        .join()
        .expect("2 MiB thread must not overflow stack");
}

#[test]
fn dropped_large_repeat_allocations_hit_work_budget() {
    let tpl = "{% for i in range(4000) %}{% set x = 'a' * 1000000 %}{% endfor %}ok";
    let err = render_template(tpl).expect_err("repeated 1 MB dropped repeats must stop");
    assert!(err.to_string().contains("too many steps"), "{err}");
}

#[test]
fn dropped_large_concat_allocations_hit_work_budget() {
    let tpl = "{% set t = 'a' * 1000000 %}{% for i in range(4000) %}{% set x = t ~ 'abcdefghij' %}{% endfor %}ok";
    let err = render_template(tpl).expect_err("repeated 1 MB dropped concats must stop");
    assert!(err.to_string().contains("too many steps"), "{err}");
}

fn fnv1a_hash(s: &str) -> u64 {
    s.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

fn sample_messages(n: usize) -> Value {
    Value::list(
        (0..n)
            .map(|i| {
                let role = match i % 4 {
                    0 => "user",
                    1 | 3 => "assistant",
                    _ => "tool",
                };
                Value::dict([
                    ("role", Value::from(role)),
                    (
                        "content",
                        Value::from(format!("{i} some words of a normal message").as_str()),
                    ),
                ])
            })
            .collect(),
    )
}

#[test]
fn stepwise_builders_with_calls_and_macros_preserve_exact_semantics() {
    // Compare exact appended content, reads between appends, and alias immutability.
    let content_and_alias = "{% set ns = namespace(t='') %}\
        {% set ns.t = ns.t + 'alpha' %}\
        {% set mid = ns.t %}\
        {% set ns.t = ns.t + '-' + 'beta' %}\
        {% set snap = ns.t %}\
        {% set ns.t = ns.t ~ ':' ~ 3 %}\
        {{ mid }}|{{ snap }}|{{ ns.t }}";
    assert_eq!(
        render_template(content_and_alias).expect("content, mid-read, and alias"),
        "alpha|alpha-beta|alpha-beta:3"
    );

    // Macro reading `ns.t` during an append sees the pre-append text.
    let macro_reads = "{% set ns = namespace(t='hi') %}\
        {% macro peek() %}[{{ ns.t }}]{% endmacro %}\
        {% set ns.t = ns.t + '!' %}\
        {% set ns.t = ns.t + peek() %}\
        {{ ns.t }}";
    assert_eq!(
        render_template(macro_reads).expect("macro read during append"),
        "hi![hi!]"
    );

    // Macro mutating `ns.t` (directly, via alias, recursively, and with a later reader)
    // must match Jinja2's left-to-right value semantics.
    let macro_mutates = "{% set ns = namespace(t='start') %}\
        {% set other = ns %}\
        {% macro clobber() %}{% set other.t = 'MUTATED' %}X{% endmacro %}\
        {% macro read_t() %}{{ ns.t }}{% endmacro %}\
        {% set ns.t = ns.t + '-1' %}\
        {% set ns.t = ns.t + clobber() + ':' + read_t() %}\
        {{ ns.t }}";
    assert_eq!(
        render_template(macro_mutates).expect("macro mutation during append"),
        "start-1X:MUTATED"
    );

    let macro_recursive = "{% set ns = namespace(t='0') %}\
        {% macro rec(n) %}{% if n > 0 %}{% set ns.t = ns.t + rec(n - 1) %}{% endif %}x{% endmacro %}\
        {% set ns.t = ns.t + rec(2) %}\
        {{ ns.t }}";
    assert_eq!(
        render_template(macro_recursive).expect("recursive macro append"),
        "0x"
    );

    // Type error on an earlier `+` short-circuits before evaluating later RHS calls.
    let short_circuit = "{% set ns = namespace(t='hi') %}\
        {% set ns.t = ns.t + 1 + raise_exception('later') %}";
    let err = render_template(short_circuit).expect_err("type error must precede later call");
    assert!(err.to_string().contains("+ does not work"), "{err}");

    // Macro returning a list that mutates `ns.l` or creates a cycle stays exact and safe.
    let list_mutates = "{% set ns = namespace(l=[1]) %}\
        {% macro boom() %}{% set ns.l = [99] %}ok{% endmacro %}\
        {% set ns.l = ns.l + [boom()] %}\
        {{ ns.l }}";
    assert_eq!(
        render_template(list_mutates).expect("list append with mutating RHS"),
        "[1, 'ok']"
    );
    let list_cycle = "{% set ns = namespace(l=[]) %}\
        {% set ns.l = ns.l + [ns] %}ok";
    let err = render_template(list_cycle).expect_err("cycle through in-place list append");
    assert!(err.to_string().contains("nests too deeply"), "{err}");

    // Stepwise conversation builders: `.strip()`, `| trim` with `~`,
    // macro calls on the right side, and char-by-char traversal across 1k, 5k, and 20k messages.
    let stripped = "{% set ns = namespace(t='') %}{% for m in messages %}{% set ns.t = ns.t + m.content.strip() %}{% endfor %}{{ ns.t }}";
    let trimmed = "{% set ns = namespace(t='') %}{% for m in messages %}{% set ns.t = ns.t ~ m.role ~ (m.content | trim) ~ '\\n' %}{% endfor %}{{ ns.t }}";
    let macroed = "{% macro say(m) %}<|{{ m.role }}|>{{ m.content | trim }}\n{% endmacro %}{% set ns = namespace(t='') %}{% for m in messages %}{% set ns.t = ns.t + say(m) %}{% endfor %}{{ ns.t }}";
    let chars = "{% for m in messages %}{% for c in m.content %}{% if c == '<' %}x{% endif %}{% endfor %}{{ m.content }}{% endfor %}";

    let cases: [(&str, &str, usize, usize, u64); 10] = [
        ("strip 1k", stripped, 1000, 33_890, 0xa1ff_09d5_f580_a929),
        ("strip 5k", stripped, 5000, 173_890, 0xb2ec_e0a5_982d_5c51),
        ("strip 20k", stripped, 20000, 708_890, 0xc210_e81d_c04f_a4bd),
        ("trim 1k", trimmed, 1000, 41_390, 0xd453_dcad_d3c9_04f9),
        ("trim 5k", trimmed, 5000, 211_390, 0xfdb5_04a0_561e_0521),
        ("trim 20k", trimmed, 20000, 858_890, 0xe24a_5239_165d_5c69),
        ("macro 1k", macroed, 1000, 45_390, 0x9af5_b35f_5e0c_eb59),
        ("macro 5k", macroed, 5000, 231_390, 0x68f5_8037_6a94_1841),
        ("macro 20k", macroed, 20000, 938_890, 0x2357_af0b_1932_44e9),
        ("chars 5k", chars, 5000, 173_890, 0xb2ec_e0a5_982d_5c51),
    ];
    for (label, source, n, want_len, want_hash) in cases {
        let out = ChatTemplate::parse(source)
            .expect("parse")
            .render(sample_messages(n), None, Vec::new())
            .unwrap_or_else(|e| panic!("{label} ({n} messages) failed: {e}"));
        assert_eq!(out.len(), want_len, "{label} length");
        assert_eq!(fnv1a_hash(&out), want_hash, "{label} hash");
    }
}

#[test]
fn many_kept_namespaces_stay_bounded() {
    // 99,000 and 300,000 kept namespaces amortize namespace pruning.
    let ns_99k = "{% set ns = namespace(l=[]) %}{% for i in range(99000) %}{% set ns.l = ns.l + [namespace(a=i)] %}{% endfor %}{{ ns.l|length }}";
    assert_eq!(
        render_template(ns_99k).expect("99,000 kept namespaces"),
        "99000"
    );
    let ns_300k = "{% set ns = namespace(l=[]) %}{% for j in range(4) %}{% for i in range(75000) %}{% set ns.l = ns.l + [namespace(a=i)] %}{% endfor %}{% endfor %}{{ ns.l|length }}";
    assert_eq!(
        render_template(ns_300k).expect("300,000 kept namespaces"),
        "300000"
    );
}

#[test]
fn repeated_compaction_walks_hit_work_budget() {
    // Repeated live-budget compaction walks over many kept empty lists charge work.
    let keep_n = 200_000usize;
    let keep_bytes = keep_n * (std::mem::size_of::<Value>() + std::mem::size_of::<Vec<Value>>());
    let pad_len = (260 << 20) - keep_bytes - 200_000;
    let compaction_churn = format!(
        "{{% set keep = namespace(l=[]) %}}\
         {{% for _ in range(1000) %}}{{% for _ in range(200) %}}{{% set keep.l = keep.l + [[]] %}}{{% endfor %}}{{% endfor %}}\
         {{% set pad = 'a' * {pad_len} %}}\
         {{% for _ in range(1000) %}}{{% for _ in range(50) %}}{{% set x = 'a' * 120000 %}}{{% set x = 0 %}}{{% endfor %}}{{% endfor %}}ok"
    );
    let err = render_template(&compaction_churn)
        .expect_err("repeated compaction walks over many kept values must hit work budget");
    assert!(err.to_string().contains("too many steps"), "{err}");
}

#[test]
fn nested_and_repeated_string_loops_and_retained_splits_stay_bounded() {
    let nested_str_loop = |k: usize, n: usize| {
        let mut s = format!("{{% set t = 'a' * {n} %}}");
        for i in 0..k {
            s += &format!("{{% for x{i} in t %}}");
        }
        s += "z";
        for _ in 0..k {
            s += "{% break %}{% endfor %}";
        }
        s + "ok"
    };

    // Oversized text loops and `| list` fail immediately.
    for (label, tpl) in [
        (
            "100 MB loop",
            "{% set t = 'a' * 100000000 %}{% for c in t %}{% break %}{% endfor %}ok".to_string(),
        ),
        (
            "20 MB loop",
            "{% set t = 'a' * 20000000 %}{% for c in t %}{% break %}{% endfor %}ok".to_string(),
        ),
        ("30 nested 2 MB loops", nested_str_loop(30, 2_000_000)),
        ("12 nested 5 MB loops", nested_str_loop(12, 5_000_000)),
        (
            "100 MB as list",
            "{% set t = 'a' * 100000000 %}{% set l = t|list %}{{ l|length }}".to_string(),
        ),
    ] {
        let err = render_template(&tpl).expect_err(label);
        assert!(err.to_string().contains("too long"), "{label}: {err}");
    }

    // Retained split lists hit live memory budget.
    for (label, tpl) in [
        (
            "split lengthened and kept",
            "{% set ns = namespace(l=[]) %}{% set s = 'ab ' * 100000 %}{% for i in range(2000) %}{% set x = s.split(' ') %}{% set x = x + ['z'] %}{% set ns.l = ns.l + [x] %}{% endfor %}{{ ns.l|length }}",
        ),
        (
            "split kept",
            "{% set ns = namespace(l=[]) %}{% set s = 'ab ' * 100000 %}{% for i in range(2000) %}{% set x = s.split(' ') %}{% set ns.l = ns.l + [x] %}{% endfor %}{{ ns.l|length }}",
        ),
    ] {
        let err = render_template(tpl).expect_err(label);
        assert!(err.to_string().contains("too much memory"), "{label}: {err}");
    }

    // Nested 1M-char loops run lazily with bounded memory while
    // repeated 1M-char loops with early break charge their scan.
    assert_eq!(
        render_template(&nested_str_loop(50, 1_000_000)).expect("50 nested 1M string loops"),
        "zok"
    );
    assert_eq!(
        render_template(&nested_str_loop(20, 1_000_000)).expect("20 nested 1M string loops"),
        "zok"
    );
    let repeat_break = "{% set s = 'a' * 1000000 %}{% for i in range(100000) %}{% for c in s %}{% break %}{% endfor %}{% endfor %}ok";
    let err = render_template(repeat_break).expect_err("100k loops over 1M text must hit work");
    assert!(err.to_string().contains("too many steps"), "{err}");

    // Filtered nested 1M-char loops account for materialized characters in live memory.
    let mut filtered_nest = String::from("{% set t = 'a' * 1000000 %}");
    for i in 0..10 {
        filtered_nest += &format!("{{% for x{i} in t if true %}}");
    }
    filtered_nest += "z";
    for _ in 0..10 {
        filtered_nest += "{% break %}{% endfor %}";
    }
    let err = render_template(&filtered_nest)
        .expect_err("nested filtered 1M string loops must hit memory or work budget");
    assert!(
        err.to_string().contains("too much memory") || err.to_string().contains("too many steps"),
        "{err}"
    );
}

#[test]
fn repeated_large_string_search_and_case_scans_hit_work_budget() {
    // Large search and case-test scans pay per byte.
    for (label, tpl) in [
        (
            "count 50 MB",
            "{% set s = 'a' * 50000000 %}{% for i in range(2000) %}{% set x = s.count('a') %}{% endfor %}ok",
        ),
        (
            "find 50 MB",
            "{% set s = 'a' * 50000000 %}{% for i in range(2000) %}{% set x = s.find('b') %}{% endfor %}ok",
        ),
        (
            "rfind 50 MB",
            "{% set s = 'a' * 50000000 %}{% for i in range(2000) %}{% set x = s.rfind('b') %}{% endfor %}ok",
        ),
        (
            "index 50 MB",
            "{% set s = 'a' * 49999999 + 'z' %}{% for i in range(2000) %}{% set x = s.index('z') %}{% endfor %}ok",
        ),
        (
            "is lower 50 MB",
            "{% set s = 'a' * 50000000 %}{% for i in range(2000) %}{% if s is lower %}{% endif %}{% endfor %}ok",
        ),
        (
            "is upper 50 MB",
            "{% set s = 'A' * 50000000 %}{% for i in range(2000) %}{% if s is upper %}{% endif %}{% endfor %}ok",
        ),
    ] {
        let err = render_template(tpl).expect_err(label);
        assert!(err.to_string().contains("too many steps"), "{label}: {err}");
    }
}

#[test]
fn repeated_large_string_predicate_wordcount_strip_and_slice_scans_hit_bounds() {
    for (label, tpl) in [
        (
            "islower method 50 MB",
            "{% set s = 'a' * 50000000 %}{% for i in range(2000) %}{% set x = s.islower() %}{% endfor %}ok",
        ),
        (
            "isdigit method 50 MB",
            "{% set s = '1' * 50000000 %}{% for i in range(2000) %}{% set x = s.isdigit() %}{% endfor %}ok",
        ),
        (
            "wordcount 50 MB",
            "{% set s = 'a' * 50000000 %}{% for i in range(2000) %}{% set x = s | wordcount %}{% endfor %}ok",
        ),
        (
            "strip spaces 50 MB",
            "{% set s = ' ' * 50000000 %}{% for i in range(2000) %}{% set x = s.strip() %}{% endfor %}ok",
        ),
        (
            "slice 1 MB 100k times",
            "{% set s = 'a' * 1000000 %}{% for i in range(100000) %}{% set x = s[0:1] %}{% endfor %}ok",
        ),
    ] {
        let err = render_template(tpl).expect_err(label);
        assert!(err.to_string().contains("too many steps"), "{label}: {err}");
    }

    // Cross-call block/loop recursion hits runtime eval depth on a 2 MiB stack
    // even when parser depth stays well under 60.
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            let block_rec = format!(
                "{{% macro m() %}}{}{{{{ m() }}}}{}{{% endmacro %}}{{{{ m() }}}}",
                "{% for _ in [1] %}{% if true %}".repeat(8),
                "{% endif %}{% endfor %}".repeat(8)
            );
            let err = render_template(&block_rec).expect_err("recursive block macro must stop");
            assert!(err.to_string().contains("nests too deeply"), "{err}");
        })
        .expect("spawn 2 MiB thread")
        .join()
        .expect("2 MiB thread must not overflow stack");
}

#[test]
fn map_list_nesting_is_checked_on_2mb_stack() {
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(|| {
            for (label, step) in [
                ("map default nesting", "{% set x = [0]|map('d',x,1) %}"),
                (
                    "map default + list nesting",
                    "{% set x = [0]|map('d',x,1)|list %}",
                ),
            ] {
                let tpl = format!("{{% set x = [0] %}}{}ok", step.repeat(400));
                let err = render_template(&tpl).expect_err(label);
                assert!(
                    err.to_string().contains("nests too deeply"),
                    "{label}: {err}"
                );
            }
        })
        .expect("spawn 2 MiB thread")
        .join()
        .expect("2 MiB thread must not overflow stack");
}

#[test]
fn long_arguments_same_key_lookup_and_multi_set_charge_work() {
    for (label, tpl) in [
        (
            "same 100 MB dict key lookup",
            "{% set k='a'*100000000 %}{% set d={k:1} %}{% for i in range(100000) %}{% set x=d[k] %}{% endfor %}ok",
        ),
        (
            "map with 50 MB attribute",
            "{{ range(100000)|map(attribute='0'*50000000)|list|length }}",
        ),
        (
            "find with 100 MB needle",
            "{% set b='a'*100000000 %}{% for i in range(100000) %}{% set x='x'.find(b) %}{% endfor %}ok",
        ),
        (
            "replace/split/count/startswith with 100 MB needle",
            "{% set b='a'*100000000 %}{% for i in range(100000) %}{% set x='x'.replace(b,'y') %}{% set x='x'.split(b) %}{% set x='x'.count(b) %}{% set x='x'.startswith(b) %}{% endfor %}ok",
        ),
    ] {
        let err = render_template(tpl).expect_err(label);
        assert!(err.to_string().contains("too many steps"), "{label}: {err}");
    }

    let names = (0..1000)
        .map(|i| format!("a{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let multi_set = format!(
        "{{% set l = range(1000)|list %}}{{% for i in range(100000) %}}{{% set {names} = l %}}{{% endfor %}}ok"
    );
    let err = render_template(&multi_set).expect_err("multi-target set must charge per name");
    assert!(err.to_string().contains("too many steps"), "{err}");
}

#[test]
fn expanding_upper_and_long_error_messages_stay_bounded() {
    let expanding = "{{ ('\u{390}' * 60000000) | upper | length }}";
    let err = render_template(expanding).expect_err("expanding upper must hit budget");
    let msg = err.to_string();
    assert!(
        msg.contains("a text is too long") || msg.contains("too much memory"),
        "{msg}"
    );

    let huge_index = "{{ 'x'.index('\x7f' * 250000000) }}";
    let err = render_template(huge_index).expect_err("huge missing substring must fail");
    let msg = err.to_string();
    assert!(
        msg.len() < 1024,
        "error message must stay bounded, got {} bytes",
        msg.len()
    );

    let long_index = "{{ 'x'.index('\x7f' * 10000000) }}";
    let err = render_template(long_index).expect_err("missing substring must fail");
    let msg = err.to_string();
    assert!(msg.contains("is not in the text"), "{msg}");
    assert!(
        msg.len() < 1024,
        "error preview must be bounded, got {} bytes",
        msg.len()
    );

    let long_raise = "{{ raise_exception('x' * 100000) }}";
    let err = render_template(long_raise).expect_err("raise_exception must fail");
    assert!(
        err.to_string().len() < 10_000,
        "raise_exception message must be bounded"
    );
}

#[test]
fn pending_string_queries_and_true_read_then_append_work() {
    let messages: Vec<Value> = (0..5000)
        .map(|i| {
            Value::dict([
                (
                    "role",
                    Value::from(if i % 2 == 0 { "user" } else { "assistant" }),
                ),
                (
                    "content",
                    Value::from(format!("{i} {}", "abcd".repeat(100)).as_str()),
                ),
            ])
        })
        .collect();
    let messages_val = Value::list(messages);

    // Truthiness check before appending does not flush the buffer.
    let tpl_if = "{% set ns = namespace(t='') %}{% for m in messages %}{% if ns.t %}{% set ns.t = ns.t + '\\n' %}{% endif %}{% set ns.t = ns.t + m.content %}{% endfor %}{{ ns.t }}";
    let out_if = ChatTemplate::parse(tpl_if)
        .expect("parse")
        .render(messages_val.clone(), None, Vec::new())
        .expect("render truthy check");
    assert!(out_if.starts_with("0 abcd"));
    assert!(out_if.ends_with(&format!("\n4999 {}", "abcd".repeat(100))));

    // Length check before appending does not flush the buffer.
    let tpl_len = "{% set ns = namespace(t='', last='') %}{% for m in messages %}{% if ns.t|length > 0 and ns.last != m.role %}{% set ns.t = ns.t ~ '<|' ~ m.role ~ '|>' %}{% endif %}{% set ns.t = ns.t ~ m.content %}{% set ns.last = m.role %}{% endfor %}{{ ns.t }}";
    let out_len = ChatTemplate::parse(tpl_len)
        .expect("parse")
        .render(messages_val.clone(), None, Vec::new())
        .expect("render length check");
    assert!(out_len.contains("<|assistant|>1 "));
    assert!(out_len.contains("<|user|>2 "));

    // endswith / startswith / [-1] / == '' on a pending string stay O(1) and preserve semantics.
    let tpl_methods = "{% set ns = namespace(t='') %}{% for m in messages %}{% if ns.t != '' and not ns.t.endswith('\\n') %}{% set ns.t = ns.t + '\\n' %}{% endif %}{% set ns.t = ns.t + m.content %}{% endfor %}{{ ns.t.startswith('0 ') }}|{{ ns.t[-1] }}|{{ ns.t|length }}";
    let out_methods = ChatTemplate::parse(tpl_methods)
        .expect("parse")
        .render(messages_val, None, Vec::new())
        .expect("render method checks");
    assert_eq!(out_methods, format!("True|d|{}", out_if.chars().count()));

    // A true read keeps the old snapshot intact while later appends reuse the buffer.
    let tpl_read = "{% set ns = namespace(t='') %}{% for i in range(1000) %}{% set ns.t = ns.t + 'abcd' %}{% endfor %}{% set snap = ns.t %}{% for i in range(1000) %}{% set ns.t = ns.t + 'xy' %}{% endfor %}{{ snap|length }}|{{ ns.t|length }}|{{ snap[-4:] }}|{{ ns.t[-4:] }}";
    let out_read = render_template(tpl_read).expect("read then append");
    assert_eq!(out_read, "4000|6000|abcd|xyxy");

    // Mutating ns.t inside an endswith argument evaluates the receiver before the argument.
    let tpl_alias = "{% set ns = namespace(t='hi') %}{% set ns.t = ns.t + '!' %}{% macro poke() %}{% set ns.t = 'nope' %}{{ '!' }}{% endmacro %}{{ ns.t.endswith(poke()) }}|{{ ns.t }}";
    assert_eq!(
        render_template(tpl_alias).expect("alias endswith"),
        "True|nope"
    );
}

#[test]
fn flat_operator_chains_render_iteratively_up_to_parser_limit() {
    for n in [125_usize, 135, 250] {
        let tpl = format!("{{{{ 1{} }}}}", " + 1".repeat(n));
        assert_eq!(
            render_template(&tpl).expect("flat addition chain"),
            (n + 1).to_string()
        );
    }
    let concat_250 = format!("{{{{ 'a'{} }}}}", " ~ 'b'".repeat(250));
    let out = render_template(&concat_250).expect("250 concat chain");
    assert_eq!(out.len(), 251);
    assert!(out.starts_with("ab"));

    let concat_300 = format!("{{{{ 'a'{} }}}}", " ~ 'b'".repeat(300));
    let err = ChatTemplate::parse(&concat_300).expect_err("300 concat chain must fail parse");
    assert!(
        err.to_string().contains("operator chain is too long"),
        "{err}"
    );

    // Precedence and associativity stay exact under iterative evaluation.
    assert_eq!(
        render_template("{{ 1 + 2 * 3 + 4 * 5 }}").expect("prec"),
        "27"
    );
    assert_eq!(render_template("{{ 10 - 3 - 2 }}").expect("left sub"), "5");
    assert_eq!(
        render_template("{{ 2 ** 3 ** 2 }}").expect("left pow"),
        "64"
    );
    assert_eq!(render_template("{{ 2 ** 3 * 4 }}").expect("pow mul"), "32");
    assert_eq!(
        render_template(&format!("{{{{ {}1 }}}}", "-".repeat(50))).expect("unary chain"),
        "1"
    );
    assert_eq!(
        render_template(&format!("{{{{ {}true }}}}", "not ".repeat(201))).expect("not chain"),
        "False"
    );
}
