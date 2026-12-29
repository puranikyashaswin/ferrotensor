//! `ferrotensor data`: raw files in, a clean training file and a held-out file out, with a
//! report that accounts for every row.

#![allow(clippy::expect_used, clippy::panic)]

mod common;

use ferrotensor_trainer::Dataset as _;
use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::process::{Command, Output};

fn ferrotensor(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ferrotensor"))
        .args(args)
        .output()
        .expect("run the ferrotensor binary")
}

fn s(p: &Path) -> &str {
    p.to_str().expect("utf-8 path")
}

fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// `ferrotensor data INPUTS --out OUT --json EXTRA`, which must succeed; its JSON object.
fn data(inputs: &[&Path], out: &Path, extra: &[&str]) -> serde_json::Value {
    let mut args = vec!["data"];
    args.extend(inputs.iter().map(|p| s(p)));
    args.extend(["--out", s(out), "--json"]);
    args.extend_from_slice(extra);
    let run = ferrotensor(&args);
    assert!(
        run.status.success(),
        "stdout: {}\nstderr: {}",
        text(&run.stdout),
        text(&run.stderr)
    );
    serde_json::from_str(&text(&run.stdout)).expect("one JSON object")
}

fn lines(path: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(path)
        .expect("read output")
        .lines()
        .map(|l| serde_json::from_str(l).expect("a JSON line"))
        .collect()
}

/// The seven counts of R4.9-6 after `rows_read` add up to it.
fn assert_sum(report: &serde_json::Value) {
    let keys = [
        "invalid",
        "exact_duplicates",
        "near_duplicates",
        "dropped_language",
        "dropped_length",
        "written_train",
        "written_eval",
    ];
    let sum: u64 = keys
        .iter()
        .map(|k| report[k].as_u64().expect("a count"))
        .sum();
    assert_eq!(Some(sum), report["rows_read"].as_u64(), "{report}");
}

fn row(prompt: &str, response: &str) -> String {
    serde_json::json!({ "prompt": prompt, "response": response }).to_string()
}

#[test]
fn every_row_is_counted_with_its_reason() {
    let dir = common::TempDir::new("wp-d-counts");
    let a = dir.path().join("a.jsonl");
    let lines_a = [
        // Line 1, after a byte order mark: kept.
        row("Name a colour.", "Blue."),
        // 2 and 3: the same text but for its whitespace.
        row(" Name  a colour. ", "Blue."),
        row("Name a\tcolour.", " Blue.\n"),
        // 4: not JSON.
        "{\"prompt\": \"cut off".to_string(),
        // 5: blank, not a row.
        String::new(),
        // 6: text that went through a wrong decoding.
        row("Say caf\u{FFFD}.", "No."),
        // 7: too short (3 characters with the line between prompt and response).
        row("a", "b"),
        // 8: an instruction row with an input.
        serde_json::json!({"instruction": "Add the numbers.", "input": "two and three", "output": "Five."})
            .to_string(),
        // 9: a conversation of one exchange with a system turn.
        serde_json::json!({"messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Capital of France?"},
            {"role": "assistant", "content": "Paris."}
        ]})
        .to_string(),
        // 10: a longer conversation, left out by name.
        serde_json::json!({"messages": [
            {"role": "user", "content": "Hi."}, {"role": "assistant", "content": "Hello."},
            {"role": "user", "content": "Bye."}, {"role": "assistant", "content": "Bye."}
        ]})
        .to_string(),
        // 11: a document among rows.
        serde_json::json!({"text": "A document."}).to_string(),
    ];
    std::fs::write(&a, format!("\u{FEFF}{}\n", lines_a.join("\n"))).expect("write a.jsonl");
    let empty = dir.path().join("empty.jsonl");
    std::fs::write(&empty, "").expect("write empty.jsonl");
    let b = dir.path().join("b.json");
    let rows_b = serde_json::json!([
        {"prompt": "Name a colour.", "response": "Blue. "},
        {"prompt": "What is two and two?", "response": "Four."}
    ]);
    std::fs::write(&b, rows_b.to_string()).expect("write b.json");

    let out = dir.path().join("out");
    let report = data(
        &[&a, &empty, &b],
        &out,
        &["--min-chars", "5", "--eval-fraction", "0"],
    );
    assert_sum(&report);
    let count = |k: &str| report[k].as_u64().expect("a count");
    assert_eq!(count("rows_read"), 12, "{report}");
    assert_eq!(count("invalid"), 4, "{report}");
    assert_eq!(count("exact_duplicates"), 3, "{report}");
    assert_eq!(count("dropped_length"), 1, "{report}");
    assert_eq!(count("written_train"), 4, "{report}");
    assert_eq!(count("written_eval"), 0, "{report}");
    assert_eq!(count("exact_clusters"), 1, "{report}");
    assert_eq!(count("blank_lines"), 1, "{report}");
    let reasons = &report["invalid_reasons"];
    for (reason, n) in [
        ("not_json", 1),
        ("broken_text", 1),
        ("long_conversation", 1),
        ("other_kind", 1),
    ] {
        assert_eq!(reasons[reason], n, "{reason}: {report}");
    }
    let named: Vec<(u64, &str)> = report["first_invalid"]
        .as_array()
        .expect("first_invalid")
        .iter()
        .map(|b| {
            (
                b["line"].as_u64().expect("line"),
                b["reason"].as_str().expect("reason"),
            )
        })
        .collect();
    assert_eq!(
        named,
        [
            (4, "not_json"),
            (6, "broken_text"),
            (10, "long_conversation"),
            (11, "other_kind")
        ]
    );
    let files: Vec<u64> = report["files"]
        .as_array()
        .expect("files")
        .iter()
        .map(|f| f["rows"].as_u64().expect("rows"))
        .collect();
    assert_eq!(files, [10, 0, 2]);

    let train = lines(&out.join("train.jsonl"));
    let expected = [
        serde_json::json!({"prompt": "Name a colour.", "response": "Blue."}),
        serde_json::json!({"prompt": "Add the numbers.\n\ntwo and three", "response": "Five."}),
        serde_json::json!({"prompt": "Capital of France?", "response": "Paris.", "system": "Be brief."}),
        serde_json::json!({"prompt": "What is two and two?", "response": "Four."}),
    ];
    assert_eq!(train, expected);
    assert_eq!(
        std::fs::read_to_string(out.join("eval.jsonl")).expect("eval"),
        ""
    );

    let dropped = lines(&out.join("dropped.jsonl"));
    let duplicates: Vec<(String, u64)> = dropped
        .iter()
        .filter(|d| d["reason"] == "exact_duplicate")
        .map(|d| {
            assert_eq!(d["duplicate_of"]["line"], 1, "{d}");
            let at = d["line"].as_u64().or(d["item"].as_u64()).expect("place");
            (d["file"].as_str().expect("file").to_string(), at)
        })
        .collect();
    assert_eq!(
        duplicates,
        [
            (s(&a).to_string(), 2),
            (s(&a).to_string(), 3),
            (s(&b).to_string(), 1)
        ]
    );
    assert_eq!(dropped.len(), 8);
    let on_disk: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(out.join("report.json")).expect("report"))
            .expect("report.json");
    assert_eq!(on_disk["rows_read"], report["rows_read"]);
    assert!(on_disk.get("seconds").is_none(), "{on_disk}");
}

/// A word for `n` from letters only, which DataTrove's normalisation leaves as it is.
fn word(mut n: usize) -> String {
    let mut w = String::new();
    loop {
        w.push(char::from(b'a' + (n % 26) as u8));
        n /= 26;
        if n == 0 {
            return w;
        }
    }
}

/// 3,000 groups of rows, more than one chunk of the reader; a group whose number is a multiple
/// of 3 or 7 has two more rows that differ from the first only in whitespace.
fn many_rows(path: &Path) -> usize {
    let mut out = String::new();
    for g in 0..3000 {
        let w = word(g);
        out.push_str(&row(
            &format!("Tell me about {w}."),
            &format!("{w} is a word."),
        ));
        out.push('\n');
        if g % 3 == 0 || g % 7 == 0 {
            out.push_str(&row(
                &format!("Tell  me about {w}."),
                &format!("{w} is a word. "),
            ));
            out.push('\n');
            out.push_str(&row(
                &format!("Tell me\tabout {w}."),
                &format!(" {w} is a word."),
            ));
            out.push('\n');
        }
    }
    std::fs::write(path, out).expect("write rows");
    3000
}

#[test]
fn the_same_input_and_seed_give_the_same_bytes_on_any_number_of_threads() {
    let dir = common::TempDir::new("wp-d-threads");
    let input = dir.path().join("rows.jsonl");
    many_rows(&input);
    let names = ["train.jsonl", "eval.jsonl", "dropped.jsonl", "report.json"];
    let mut first: Option<Vec<Vec<u8>>> = None;
    // One folder for every run, as report.json names it.
    let out = dir.path().join("out");
    for threads in ["1", "4", "3"] {
        data(&[&input], &out, &["--seed", "7", "--threads", threads]);
        let bytes: Vec<Vec<u8>> = names
            .iter()
            .map(|n| std::fs::read(out.join(n)).expect("output"))
            .collect();
        std::fs::remove_dir_all(&out).expect("remove out");
        match &first {
            None => first = Some(bytes),
            Some(first) => {
                for (name, (a, b)) in names.iter().zip(first.iter().zip(&bytes)) {
                    assert!(a == b, "{name} differs with --threads {threads}");
                }
            }
        }
    }
    // Another seed gives another split.
    let out = dir.path().join("seed8");
    data(&[&input], &out, &["--seed", "8"]);
    let eval = std::fs::read(out.join("eval.jsonl")).expect("eval");
    assert!(first.is_some_and(|f| f[1] != eval));
}

#[test]
fn no_duplicate_lies_on_both_sides_of_the_split() {
    let dir = common::TempDir::new("wp-d-sides");
    let input = dir.path().join("rows.jsonl");
    let groups = many_rows(&input);
    let out = dir.path().join("out");
    let report = data(&[&input], &out, &["--eval-fraction", "0.2"]);
    assert_sum(&report);
    let group_of = |row: &serde_json::Value| {
        row["prompt"]
            .as_str()
            .and_then(|p| p.split_whitespace().nth(3))
            .map(|w| {
                w.trim_matches(|c: char| !c.is_ascii_alphabetic())
                    .to_string()
            })
            .expect("a group word")
    };
    let mut side: HashMap<String, &str> = HashMap::new();
    for (name, file) in [("train", "train.jsonl"), ("eval", "eval.jsonl")] {
        for row in lines(&out.join(file)) {
            let previous = side.insert(group_of(&row), name);
            assert!(previous.is_none(), "{row} is in {previous:?} too");
        }
    }
    assert_eq!(side.len(), groups);
    assert_eq!(report["written_eval"], 600, "{report}");
    let duplicates = (0..3000).filter(|g| g % 3 == 0 || g % 7 == 0).count() as u64 * 2;
    assert_eq!(report["exact_duplicates"].as_u64(), Some(duplicates));
}

/// The clusters of `dropped.jsonl` as `[kept, [dropped...]]` by file name and line, sorted.
fn clusters(out: &Path, reason: &str) -> Vec<(String, Vec<String>)> {
    let place = |d: &serde_json::Value| {
        let file = Path::new(d["file"].as_str().expect("file"))
            .file_name()
            .expect("a file name")
            .to_string_lossy()
            .into_owned();
        format!("{file}:{}", d["line"])
    };
    let mut kept: std::collections::BTreeMap<String, Vec<String>> = Default::default();
    for d in lines(&out.join("dropped.jsonl")) {
        if d["reason"] == reason {
            kept.entry(place(&d["duplicate_of"]))
                .or_default()
                .push(place(&d));
        }
    }
    kept.into_iter().collect()
}

/// The clusters that DataTrove 0.11.0 made of a fixture (`scripts/data_vs_datatrove.py run`).
/// `documents.jsonl` holds synthetic documents that form seven near-duplicate clusters there and
/// twenty-five that form none, with a byte order mark, an exact duplicate in other case, accents,
/// punctuation and spacing, a broken line and a blank one; `rows.jsonl` holds written rows.
fn datatrove_clusters(name: &str, reason: &str) -> Vec<(String, Vec<String>)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/wp_d")
        .join(name);
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json");
    assert_eq!(
        json["made_by"],
        "datatrove 0.11.0, spacy 3.8.21, numpy 2.6.0"
    );
    let mut out: Vec<(String, Vec<String>)> =
        serde_json::from_value(json[reason].clone()).expect("clusters");
    out.sort();
    out
}

#[test]
fn near_and_exact_clusters_are_datatroves() {
    for (name, expected) in [
        ("documents.jsonl", "documents.datatrove.json"),
        ("rows.jsonl", "rows.datatrove.json"),
    ] {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/wp_d")
            .join(name);
        let dir = common::TempDir::new("wp-d-datatrove");
        let out = dir.path().join("out");
        let report = data(&[&fixture], &out, &["--eval-fraction", "0.1"]);
        assert_sum(&report);
        for reason in ["exact_duplicate", "near_duplicate"] {
            assert_eq!(
                clusters(&out, reason),
                datatrove_clusters(expected, reason),
                "{name}: {reason}"
            );
        }
        // No cluster lies on both sides: of each, only the kept row is written, once.
        let side = |stem: &str| {
            ["jsonl", "txt"]
                .iter()
                .find_map(|ext| std::fs::read_to_string(out.join(format!("{stem}.{ext}"))).ok())
                .expect("an output file")
        };
        let written = side("train") + &side("eval");
        let source: Vec<serde_json::Value> = std::fs::read_to_string(&fixture)
            .expect("fixture")
            .trim_start_matches('\u{feff}')
            .lines()
            .map(|l| serde_json::from_str(l).unwrap_or(serde_json::Value::Null))
            .collect();
        let text_of = |at: &str| {
            let line: usize = at
                .rsplit(':')
                .next()
                .and_then(|n| n.parse().ok())
                .expect("line");
            let row = &source[line - 1];
            row["text"].as_str().map_or_else(
                || row["response"].as_str().expect("response").to_string(),
                str::to_string,
            )
        };
        for reason in ["exact_duplicate", "near_duplicate"] {
            for (kept, dropped) in clusters(&out, reason) {
                assert_eq!(written.matches(&text_of(&kept)).count(), 1, "{kept}");
                for d in dropped {
                    assert!(!written.contains(&text_of(&d)), "{d} was written");
                }
            }
        }
    }
}

#[test]
fn rows_that_differ_in_numbers_case_punctuation_or_accents_all_stay() {
    let dir = common::TempDir::new("wp-d-differ");
    let input = dir.path().join("rows.jsonl");
    let pairs = [
        ("Calculate the sum of 2+2.", "4"),
        ("Calculate the sum of 8+5.", "13"),
        ("Add 1,250 and 3.", "1,253"),
        ("Add 1,251 and 3.", "1,254"),
        ("Write true in Python.", "True"),
        ("Write TRUE in Python.", "TRUE"),
        ("Is x<y?", "x<y"),
        ("Is x>y?", "x>y"),
        ("Simplify x+1.", "x+1"),
        ("Simplify x-1.", "x-1"),
        ("¿Qué es un año?", "Doce meses."),
        ("¿Qué es un ano?", "Doce meses."),
    ];
    let lines: Vec<String> = pairs.iter().map(|(p, r)| row(p, r)).collect();
    std::fs::write(&input, lines.join("\n")).expect("write rows");
    let out = dir.path().join("out");
    let report = data(&[&input], &out, &["--eval-fraction", "0"]);
    assert_eq!(report["exact_duplicates"], 0, "{report}");
    assert_eq!(report["written_train"], pairs.len(), "{report}");
}

#[test]
fn documents_become_text_lines() {
    let dir = common::TempDir::new("wp-d-docs");
    let txt = dir.path().join("docs.txt");
    // Documents are compared as DataTrove compares them, but numbers count.
    std::fs::write(
        &txt,
        "First document.\n\nSecond, document!\nsecond document\nThird one.\nPage 1 of 2.\nPage 2 of 2.\n",
    )
    .expect("write docs.txt");
    let jsonl = dir.path().join("more.jsonl");
    std::fs::write(
        &jsonl,
        format!(
            "{}\n{}\n",
            serde_json::json!({"text": "Fourth\nwith a line break.", "url": "x"}),
            serde_json::json!({"prompt": "p", "response": "r"})
        ),
    )
    .expect("write more.jsonl");
    let out = dir.path().join("out");
    let report = data(&[&txt, &jsonl], &out, &["--eval-fraction", "0"]);
    assert_sum(&report);
    assert_eq!(report["kind"], "documents");
    assert_eq!(report["exact_duplicates"], 1);
    assert_eq!(report["invalid_reasons"]["other_kind"], 1);
    assert_eq!(
        std::fs::read_to_string(out.join("train.txt")).expect("train.txt"),
        "First document.\nSecond, document!\nThird one.\nPage 1 of 2.\nPage 2 of 2.\nFourth\nwith a line break.\n"
    );
}

#[test]
fn refuses_before_reading_and_leaves_no_file() {
    let dir = common::TempDir::new("wp-d-refuse");
    let rows = dir.path().join("rows.jsonl");
    std::fs::write(&rows, format!("{}\n", row("p", "r"))).expect("write rows");
    let docs = dir.path().join("docs.txt");
    std::fs::write(&docs, "a document\n").expect("write docs");
    let csv = dir.path().join("rows.csv");
    std::fs::write(&csv, "prompt,response\np,r\n").expect("write csv");
    let bad_csv = dir.path().join("bad_header.csv");
    std::fs::write(&bad_csv, "question,answer\np,r\n").expect("write bad csv");
    let empty_csv = dir.path().join("empty.csv");
    std::fs::write(&empty_csv, "").expect("write empty csv");
    let tsv = dir.path().join("rows.tsv");
    std::fs::write(&tsv, "prompt\tresponse\np\tr\n").expect("write tsv");
    let out = dir.path().join("out");
    let busy = dir.path().join("busy");
    std::fs::create_dir(&busy).expect("mkdir busy");
    std::fs::write(busy.join("train.jsonl"), "keep me\n").expect("write busy");
    let missing = dir.path().join("missing.jsonl");
    let cases: [(&[&str], &str); 9] = [
        (&[s(&rows), s(&docs)], "one run takes one kind"),
        (&[s(&csv), s(&docs)], "one run takes one kind"),
        (&[s(&tsv)], "not .jsonl, .json, .csv or .txt"),
        (&[s(&bad_csv)], "the columns are `question`, `answer`"),
        (&[s(&empty_csv)], "the file is empty"),
        (&[s(&missing)], "does not exist"),
        (&[s(&rows), "--eval-fraction", "1"], "--eval-fraction"),
        (
            &[s(&rows), "--min-chars", "9", "--max-chars", "3"],
            "--min-chars",
        ),
        (&[s(&rows), "--threads", "0"], "--threads"),
    ];
    for (args, message) in cases {
        let mut all = vec!["data", "--out", s(&out), "--json"];
        all.extend_from_slice(args);
        let run = ferrotensor(&all);
        assert_eq!(
            run.status.code(),
            Some(2),
            "{args:?}: {}",
            text(&run.stderr)
        );
        let json: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("error json");
        let error = json["error"].as_str().expect("error");
        assert!(error.contains(message), "{args:?}: {error}");
        assert!(!out.exists(), "{args:?} made {}", out.display());
    }
    let run = ferrotensor(&["data", s(&rows), "--out", s(&busy), "--json"]);
    assert_eq!(run.status.code(), Some(2));
    assert!(text(&run.stdout).contains("exists already"));
    let left: BTreeSet<String> = std::fs::read_dir(&busy)
        .expect("list busy")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(left, BTreeSet::from(["train.jsonl".to_string()]));
    assert_eq!(
        std::fs::read_to_string(busy.join("train.jsonl")).expect("busy"),
        "keep me\n"
    );
    // Nothing left to write is refused too, and leaves no file.
    let bad = dir.path().join("bad.jsonl");
    std::fs::write(&bad, "not json\n").expect("write bad");
    let run = ferrotensor(&["data", s(&bad), "--out", s(&out), "--json"]);
    assert_eq!(run.status.code(), Some(2));
    assert!(text(&run.stdout).contains("no row is left to write"));
    let made: Vec<_> = std::fs::read_dir(&out).map_or_else(|_| Vec::new(), |d| d.collect());
    assert!(made.is_empty(), "{made:?}");
}

#[test]
fn csv_rows_are_cleaned_deduplicated_and_split() {
    let dir = common::TempDir::new("wp-d-csv");
    common::write_tiny_tokenizer(dir.path());
    let prompt_csv = dir.path().join("a.csv");
    // BOM, CRLF, quoted comma, doubled quotes, embedded newline, empty system cell, blank line,
    // exact duplicate, wrong column counts, empty response, broken text.
    let csv_a = "\u{feff}prompt,response,system\r\n\
                 \"Name a colour, please.\",\"He said \"\"blue\"\".\",\r\n\
                 \"Name  a colour, please.\",\"He said \"\"blue\"\".\",Ignored system\r\n\
                 \"Two\nlines\",\"Answer\r\nhere\",Be brief\r\n\
                 \r\n\
                 only_one_field\r\n\
                 too,many,fields,here\r\n\
                 Missing response,\" \",\r\n\
                 Broken,caf\u{fffd},\r\n";
    std::fs::write(&prompt_csv, csv_a).expect("write a.csv");

    let instr_csv = dir.path().join("b.csv");
    let csv_b = "instruction,input,output\n\
                 Add the numbers.,two and three,Five.\n\
                 Capital of France?,,Paris.\n\
                 ,no instruction,Ignored.\n";
    std::fs::write(&instr_csv, csv_b).expect("write b.csv");

    // A JSONL row that duplicates the first CSV row (whitespace only).
    let extra_jsonl = dir.path().join("c.jsonl");
    std::fs::write(
        &extra_jsonl,
        format!(
            "{}\n{}\n",
            row("Name a colour, please.", "He said \"blue\". "),
            row("What is two and two?", "Four.")
        ),
    )
    .expect("write c.jsonl");

    let out = dir.path().join("out");
    let report = data(
        &[&prompt_csv, &instr_csv, &extra_jsonl],
        &out,
        &["--eval-fraction", "0"],
    );
    assert_sum(&report);
    let count = |k: &str| report[k].as_u64().expect("a count");
    assert_eq!(count("rows_read"), 12, "{report}");
    assert_eq!(count("invalid"), 5, "{report}");
    assert_eq!(count("exact_duplicates"), 2, "{report}");
    assert_eq!(count("written_train"), 5, "{report}");
    assert_eq!(count("written_eval"), 0, "{report}");
    assert_eq!(count("blank_lines"), 1, "{report}");
    assert_eq!(report["invalid_reasons"]["wrong_columns"], 2, "{report}");
    assert_eq!(report["invalid_reasons"]["empty"], 2, "{report}");
    assert_eq!(report["invalid_reasons"]["broken_text"], 1, "{report}");

    // Line numbers in a.csv account for the 3-line quoted record on lines 4-6 and blank line 7.
    let named: Vec<(String, u64, &str)> = report["first_invalid"]
        .as_array()
        .expect("first_invalid")
        .iter()
        .map(|b| {
            let file = Path::new(b["file"].as_str().expect("file"))
                .file_name()
                .expect("name")
                .to_string_lossy()
                .into_owned();
            (
                file,
                b["line"].as_u64().expect("line"),
                b["reason"].as_str().expect("reason"),
            )
        })
        .collect();
    assert_eq!(
        named,
        [
            ("a.csv".to_string(), 8, "wrong_columns"),
            ("a.csv".to_string(), 9, "wrong_columns"),
            ("a.csv".to_string(), 10, "empty"),
            ("a.csv".to_string(), 11, "broken_text"),
            ("b.csv".to_string(), 4, "empty"),
        ]
    );

    let train = lines(&out.join("train.jsonl"));
    assert_eq!(
        train,
        [
            serde_json::json!({"prompt": "Name a colour, please.", "response": "He said \"blue\"."}),
            serde_json::json!({"prompt": "Two\nlines", "response": "Answer\r\nhere", "system": "Be brief"}),
            serde_json::json!({"prompt": "Add the numbers.\n\ntwo and three", "response": "Five."}),
            serde_json::json!({"prompt": "Capital of France?", "response": "Paris."}),
            serde_json::json!({"prompt": "What is two and two?", "response": "Four."}),
        ]
    );

    let dropped = lines(&out.join("dropped.jsonl"));
    let dups: Vec<(String, u64, u64)> = dropped
        .iter()
        .filter(|d| d["reason"] == "exact_duplicate")
        .map(|d| {
            let file = Path::new(d["file"].as_str().expect("file"))
                .file_name()
                .expect("name")
                .to_string_lossy()
                .into_owned();
            (
                file,
                d["line"].as_u64().expect("line"),
                d["duplicate_of"]["line"].as_u64().expect("dup line"),
            )
        })
        .collect();
    assert_eq!(
        dups,
        [("a.csv".to_string(), 3, 2), ("c.jsonl".to_string(), 1, 2),]
    );

    let tokenizer = ferrotensor_loader::Tokenizer::from_file(dir.path().join("tokenizer.json"))
        .expect("tokenizer");
    let loaded = ferrotensor_trainer::TextDataset::from_jsonl_sft(
        out.join("train.jsonl"),
        &tokenizer,
        true,
        64,
    )
    .expect("train.jsonl from CSV");
    assert_eq!(loaded.len(), 5);
}

#[test]
fn csv_syntax_errors_exit_with_code_2_and_leave_no_file() {
    let dir = common::TempDir::new("wp-d-csv-bad");
    let out = dir.path().join("out");
    let cases: [(&str, &[u8], &str); 4] = [
        (
            "unclosed.csv",
            b"prompt,response\na,b\nc,\"d\ne\n",
            "line 3: a double quote opens",
        ),
        (
            "after_quote.csv",
            b"prompt,response\n\"a\nb\"c,d\n",
            "line 3: text after the double quote",
        ),
        (
            "bare_quote.csv",
            b"prompt,response\na,b\nit is 5\" long,d\n",
            "line 3: a double quote inside",
        ),
        (
            "latin1.csv",
            b"prompt,response\na,b\nc,caf\xe9\n",
            "line 3: not UTF-8 text",
        ),
    ];
    for (name, bytes, message) in cases {
        let path = dir.path().join(name);
        std::fs::write(&path, bytes).expect("write bad csv");
        let run = ferrotensor(&["data", s(&path), "--out", s(&out), "--json"]);
        assert_eq!(
            run.status.code(),
            Some(2),
            "{name}: stdout={} stderr={}",
            text(&run.stdout),
            text(&run.stderr)
        );
        let json: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("error json");
        let error = json["error"].as_str().expect("error");
        assert!(error.contains(message), "{name}: {error}");
        let made: Vec<_> = std::fs::read_dir(&out).map_or_else(|_| Vec::new(), |d| d.collect());
        assert!(made.is_empty(), "{name} left {made:?}");
    }
}

/// Rows in the words of the tiny test tokenizer. DataTrove's normalisation turns every number
/// into 0, so a word of letters tells the rows apart (the tokenizer reads it as `<unk>`).
fn tiny_rows(path: &Path) {
    let mut out = String::new();
    for i in 0..40 {
        let (a, b) = (4 + i % 50, 4 + (i * 7) % 50);
        out.push_str(&row(
            &format!("w{a} {} w{b}", word(i)),
            &format!("w{b} w{a}"),
        ));
        out.push('\n');
    }
    std::fs::write(path, out).expect("write tiny rows");
}

#[test]
fn finetune_reads_the_output_with_no_edit() {
    let dir = common::TempDir::new("wp-d-reader");
    common::write_tiny_tokenizer(dir.path());
    let input = dir.path().join("raw.jsonl");
    tiny_rows(&input);
    let out = dir.path().join("out");
    let report = data(&[&input], &out, &["--eval-fraction", "0.25"]);
    let tokenizer = ferrotensor_loader::Tokenizer::from_file(dir.path().join("tokenizer.json"))
        .expect("tokenizer");
    // The reader `finetune` and `train` use for a `.jsonl` file.
    for (file, key) in [
        ("train.jsonl", "written_train"),
        ("eval.jsonl", "written_eval"),
    ] {
        let rows =
            ferrotensor_trainer::TextDataset::from_jsonl_sft(out.join(file), &tokenizer, true, 64)
                .unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(Some(rows.len() as u64), report[key].as_u64(), "{file}");
    }
    assert_eq!(report["written_eval"], 10, "{report}");
}

#[test]
#[ignore = "needs a GPU"]
fn finetune_trains_on_the_output() {
    let model = common::TempDir::new("wp-d-model");
    common::write_tiny_llama(model.path());
    common::write_tiny_tokenizer(model.path());
    let dir = common::TempDir::new("wp-d-train");
    let input = dir.path().join("raw.jsonl");
    tiny_rows(&input);
    let data_dir = dir.path().join("data");
    data(&[&input], &data_dir, &["--eval-fraction", "0.25"]);
    let run_dir = dir.path().join("run");
    let run = ferrotensor(&[
        "finetune",
        "--model",
        s(model.path()),
        "--data",
        s(&data_dir.join("train.jsonl")),
        "--eval-data",
        s(&data_dir.join("eval.jsonl")),
        "--out",
        s(&run_dir),
        "--seq-len",
        "64",
        "--max-steps",
        "2",
        "--lora-rank",
        "4",
        "--memory-mib",
        "100000",
        "--json",
    ]);
    assert!(
        run.status.success(),
        "stdout: {}\nstderr: {}",
        text(&run.stdout),
        text(&run.stderr)
    );
    let json: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("finetune json");
    assert_eq!(json["steps"], 2, "{json}");
    assert!(
        json["eval_loss_after"].as_f64().is_some_and(f64::is_finite),
        "{json}"
    );
}
