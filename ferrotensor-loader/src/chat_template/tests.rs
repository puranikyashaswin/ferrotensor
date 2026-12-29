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

            // Even a deeply nested Value built directly in Rust formats and drops iteratively.
            let mut deep = Value::Int(0);
            for _ in 0..200_000 {
                deep = Value::list(vec![deep]);
            }
            assert!(!format!("{deep:?}").is_empty());
            drop(deep);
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

/// Runs `f` on a thread with the 2 MiB of stack a new thread has by default.
fn on_2mb_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(f)
        .expect("spawn 2 MiB thread")
        .join()
        .expect("2 MiB thread must not overflow stack");
}

#[test]
fn recursive_macros_within_the_limits_are_an_error_and_not_an_overflow() {
    on_2mb_stack(|| {
        let flat = format!(
            "{{% macro f() %}}{{{{ f(){} }}}}{{% endmacro %}}{{{{ f() }}}}",
            "+1".repeat(250)
        );
        // The deepest recursion found: every macro call inside the most blocks
        // and the deepest expression that are read.
        let call = format!(
            "{}f(){}{}",
            "dict(a=".repeat(29),
            ")".repeat(29),
            "+1".repeat(226)
        );
        let (open, close) = ("{% for i in [1] %}".repeat(58), "{% endfor %}".repeat(58));
        let worst =
            format!("{{% macro f() %}}{open}{{{{ {call} }}}}{close}{{% endmacro %}}{{{{ f() }}}}");
        for source in [flat, worst] {
            let err = render_template(&source).expect_err("endless recursion");
            assert!(err.to_string().contains("calls itself too deeply"), "{err}");
        }
    });
}

/// Uses two lists that hold themselves twice, `doublings` times over, and
/// checks that the step limit ends it.
fn check_shared_lists(leaf: &str, doublings: usize, used: &str) {
    let source = format!(
        "{{% set ns = namespace(a=[{leaf}], b=[{leaf}]) %}}\
         {{% for i in range({doublings}) %}}\
         {{% set ns.a = [ns.a, ns.a] %}}{{% set ns.b = [ns.b, ns.b] %}}\
         {{% endfor %}}{used}"
    );
    let start = std::time::Instant::now();
    let got = render_template(&source);
    let took = start.elapsed();
    assert!(took.as_secs() < 60, "{used} {doublings}: {took:?}");
    let err = got.expect_err(used).to_string();
    assert!(err.contains("too many steps"), "{used} {doublings}: {err}");
}

#[test]
fn walks_of_shared_lists_stop_at_the_step_limit() {
    on_2mb_stack(|| {
        for used in ["{{ ns.a == ns.b }}", "{{ ns.a }}"] {
            check_shared_lists("1", 60, used);
        }
        // A long text is one value, not a step for each byte.
        let long = "{{ ('x' * 4000000) == ('x' * 4000000) }}";
        assert_eq!(render_template(long).as_deref(), Ok("True"));
    });
}

#[test]
#[ignore = "takes minutes in a debug build"]
fn every_walk_of_shared_lists_stops_at_the_step_limit() {
    on_2mb_stack(|| {
        let compared = [
            "{{ ns.a == ns.b }}",
            "{{ ns.a != ns.b }}",
            "{{ ns.a is eq(ns.b) }}",
            "{{ [ns.a].count(ns.b) }}",
            "{{ ns.a < ns.b }}",
            "{{ [ns.a, ns.b] | sort }}",
            "{{ [ns.a, ns.b] | max }}",
            "{{ [ns.a, ns.b] | unique | length }}",
            "{{ ns.a in [ns.b] }}",
        ];
        let printed = [
            "{{ ns.a }}",
            "{{ {'k': ns.a} }}",
            "{{ {ns.a: 1} }}",
            "{{ ns.a ~ '' }}",
            "{{ ns.a | string }}",
            "{% filter upper %}{{ ns.a }}{% endfilter %}",
            "{{ [ns.a] | join }}",
            "{{ [1, 2] | join(ns.a) }}",
            "{{ ns.a is lower }}",
            "{{ raise_exception(ns.a) }}",
            "{{ [1].index(ns.a) }}",
            "{{ ns.a | tojson }}",
        ];
        for used in compared.into_iter().chain(printed) {
            check_shared_lists("1", 24, used);
            check_shared_lists("1", 60, used);
        }
        // Long texts and long keys: comparing them takes steps by their length.
        for used in compared {
            check_shared_lists("'x' * 1000000", 60, used);
            check_shared_lists("{'x' * 1000000: 1}", 60, used);
        }
    });
}

#[test]
fn a_list_put_into_itself_many_times_is_an_error_and_not_an_overflow() {
    on_2mb_stack(|| {
        let source = "{% set ns = namespace(a=[]) %}{% for i in range(100000) %}\
                      {% set ns.a = [ns.a] %}{% endfor %}{{ ns.a | length }}";
        let err = render_template(source).expect_err("a deep list");
        assert!(err.to_string().contains("nests too deeply"), "{err}");
    });
}

/// Repeats `used`, which would run for minutes if copies were free, and checks
/// that the step limit ends it.
fn check_copies(setup: &str, used: &str) {
    let source = format!("{setup}{{% for i in range(100000) %}}{used}{{% endfor %}}");
    let err = render_template(&source).expect_err(used).to_string();
    assert!(err.contains("too many steps"), "{used}: {err}");
}

const LARGE_LIST: &str = "{% set l = range(100000) | list %}";
const LARGE_TEXT: &str = "{% set s = 'a' * 10000000 %}";

#[test]
fn copies_of_large_lists_and_texts_stop_at_the_step_limit() {
    on_2mb_stack(|| {
        check_copies(LARGE_LIST, "{% set m = l + [1] %}");
        check_copies(LARGE_LIST, "{% set m = l | reverse | list %}");
        check_copies(LARGE_TEXT, "{% set t = s + 'b' %}");
    });
}

#[test]
#[ignore = "takes minutes in a debug build"]
fn every_copy_of_large_values_stops_at_the_step_limit() {
    on_2mb_stack(|| {
        for used in [
            "l | reverse | list",
            "l[::-1]",
            "l | sort",
            "l | unique",
            "l | join",
            "l | map('string')",
            "l | map(attribute='a')",
            "l | select",
            "l | rejectattr('a')",
        ] {
            check_copies(LARGE_LIST, &format!("{{% set m = {used} %}}"));
        }
        for used in [
            "s ~ 'b'",
            "'b' in s",
            "s | upper",
            "s | title",
            "s | e",
            "s | trim",
            "s.split('x')",
            "s | replace('a', 'b')",
            "s | length",
            "[s] | join",
        ] {
            check_copies(LARGE_TEXT, &format!("{{% set t = {used} %}}"));
        }
        let grown = "{% set ns = namespace(d={}) %}";
        check_copies(grown, "{% set ns.d = dict(ns.d, {i: 1}) %}");
        // Every place matches, and every name is passed over.
        check_copies(LARGE_TEXT, "{% set n = s.count('a') %}");
        let mapping = "{% set ns = namespace(d={}) %}{% for i in range(3000) %}\
                       {% set ns.d = dict(ns.d, {i: 1}) %}{% endfor %}";
        check_copies(mapping, "{% set x = ns.d.none %}");
    });
}

#[test]
fn a_large_mapping_keeps_its_order_and_keys() {
    let source = "{% set d = dict({'a': 1, 'b': 2}, {'c': 3, 'a': 4, 'd': 5, 'e': 6, 'f': 7}, \
                  g=8, b=9, h=0, i=1, c=2) %}{{ d.keys() | join }} {{ d.values() | join }} \
                  {{ {1: 'a', 1.0: 'b', True: 'c', '1': 'd', 2: 'e', 3: 'f', 4: 'g'} }}";
    let want = "abcdefghi 492567801 \
                {'1': 'd', '1.0': 'b', 'True': 'c', '2': 'e', '3': 'f', '4': 'g'}";
    assert_eq!(render_template(source).as_deref(), Ok(want));
}

fn chat_of(n: usize) -> Value {
    let message = |i: usize| {
        let role = if i.is_multiple_of(2) {
            "user"
        } else {
            "assistant"
        };
        let content = Value::str(format!("message {i}"));
        Value::dict([("role", Value::str(role)), ("content", content)])
    };
    Value::list((0..n).map(message).collect())
}

#[test]
fn long_chats_and_many_tools_still_print() {
    on_2mb_stack(|| {
        let turns = "{% for m in messages %}{% if m.role == 'user' %}<u>{% else %}<a>{% endif %}\
                     {{ m.content | trim }}\n{% endfor %}";
        let template = ChatTemplate::parse(turns).expect("a template");
        let printed = template
            .render(chat_of(5_001), None, Vec::new())
            .expect("a long chat");
        assert_eq!(printed.lines().count(), 5_001);

        let parameter = Value::dict([("type", Value::str("string"))]);
        let tool = Value::dict([
            ("name", Value::str("f")),
            (
                "parameters",
                Value::dict([("a", parameter.clone()), ("b", parameter)]),
            ),
        ]);
        let source = format!("{{% for t in tools %}}{{{{ t | tojson }}}}\n{{% endfor %}}{turns}");
        let template = ChatTemplate::parse(&source).expect("a template");
        let printed = template
            .render(chat_of(401), Some(Value::list(vec![tool; 200])), Vec::new())
            .expect("a chat with many tools");
        assert_eq!(printed.lines().count(), 601);
    });
}

#[test]
fn a_long_chat_can_be_scanned_once_for_each_of_its_messages() {
    on_2mb_stack(|| {
        // Each compares more than a million pairs of values.
        let users = "messages | selectattr('role','equalto','user') | list | length";
        for (scan, found) in [(users, "501,"), ("m in messages", "True,")] {
            let source = format!("{{% for m in messages %}}{{{{ {scan} }}}},{{% endfor %}}");
            let template = ChatTemplate::parse(&source).expect("a template");
            let printed = template.render(chat_of(1_001), None, Vec::new());
            assert_eq!(printed.expect(scan), found.repeat(1_001));
        }
    });
}
