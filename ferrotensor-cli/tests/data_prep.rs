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

/// The seven counts after `rows_read` add up to it.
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
    let dir = common::TempDir::new("data-prep-counts");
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
    let dir = common::TempDir::new("data-prep-threads");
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
    let dir = common::TempDir::new("data-prep-sides");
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
    let eval = report["written_eval"].as_u64().expect("written_eval");
    assert!(
        (500..=700).contains(&eval),
        "expected ~20% of 3000 rows in eval, got {eval}: {report}"
    );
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

/// Expected clusters from a fixture JSON file. For documents (`documents.datatrove.json`), the
/// reference was produced by DataTrove 0.11.0 directly; for prompt/response rows
/// (`rows.expected.json`), the fixture reflects the prompt/response boundary separator, response
/// band agreement and common-shingle filtering.
fn fixture_clusters(name: &str, reason: &str, check_datatrove: bool) -> Vec<(String, Vec<String>)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/data_prep")
        .join(name);
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json");
    if check_datatrove {
        assert_eq!(
            json["made_by"],
            "datatrove 0.11.0, spacy 3.8.21, numpy 2.6.0"
        );
    }
    let mut out: Vec<(String, Vec<String>)> =
        serde_json::from_value(json[reason].clone()).expect("clusters");
    out.sort();
    out
}

#[test]
fn near_and_exact_clusters_are_datatroves() {
    for (name, expected, check_datatrove) in [
        ("documents.jsonl", "documents.datatrove.json", true),
        ("rows.jsonl", "rows.expected.json", false),
    ] {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/data_prep")
            .join(name);
        let dir = common::TempDir::new("data-prep-datatrove");
        let out = dir.path().join("out");
        let report = data(&[&fixture], &out, &["--eval-fraction", "0.1"]);
        assert_sum(&report);
        for reason in ["exact_duplicate", "near_duplicate"] {
            assert_eq!(
                clusters(&out, reason),
                fixture_clusters(expected, reason, check_datatrove),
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
        let row_at = |at: &str| -> &serde_json::Value {
            let line: usize = at
                .rsplit(':')
                .next()
                .and_then(|n| n.parse().ok())
                .expect("line");
            &source[line - 1]
        };
        let written_rows: Vec<serde_json::Value> = if report["kind"] == "rows" {
            written
                .lines()
                .map(|l| serde_json::from_str(l).expect("written row json"))
                .collect()
        } else {
            Vec::new()
        };
        for reason in ["exact_duplicate", "near_duplicate"] {
            for (kept, dropped) in clusters(&out, reason) {
                let kept_row = row_at(&kept);
                if let Some(doc) = kept_row["text"].as_str() {
                    assert_eq!(written.matches(doc).count(), 1, "{kept}");
                    for d in dropped {
                        let d_doc = row_at(&d)["text"].as_str().expect("doc text");
                        assert!(!written.contains(d_doc), "{d} was written");
                    }
                } else {
                    assert_eq!(
                        written_rows.iter().filter(|r| *r == kept_row).count(),
                        1,
                        "{kept}"
                    );
                    for d in dropped {
                        let d_row = row_at(&d);
                        assert!(!written_rows.contains(d_row), "{d} was written");
                    }
                }
            }
        }
    }
}

#[test]
fn rows_that_differ_in_numbers_case_punctuation_or_accents_all_stay() {
    let dir = common::TempDir::new("data-prep-differ");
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
    let dir = common::TempDir::new("data-prep-docs");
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
    let dir = common::TempDir::new("data-prep-refuse");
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
    let cases: [(&[&str], &str); 10] = [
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
        (&[s(&rows), "--threads", "100000"], "--threads"),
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
    let dir = common::TempDir::new("data-prep-csv");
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
    let dir = common::TempDir::new("data-prep-csv-bad");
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
    let dir = common::TempDir::new("data-prep-reader");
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
    let written_train = report["written_train"].as_u64().expect("written_train");
    let written_eval = report["written_eval"].as_u64().expect("written_eval");
    assert_eq!(written_train + written_eval, 40, "{report}");
    assert!(written_train > 0 && written_eval > 0, "{report}");
}

#[test]
#[ignore = "needs a GPU"]
fn finetune_trains_on_the_output() {
    let model = common::TempDir::new("data-prep-model");
    common::write_tiny_llama(model.path());
    common::write_tiny_tokenizer(model.path());
    let dir = common::TempDir::new("data-prep-train");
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

#[test]
fn prompt_and_response_boundary_keeps_shifted_rows_apart() {
    let dir = common::TempDir::new("data-prep-boundary");
    let input = dir.path().join("rows.jsonl");
    let body = [
        row("a b", "c"),
        row("a", "b c"),
        row("Complete: the cat sat on", "the mat."),
        row("Complete: the cat sat on the", "mat."),
        row(
            "alpha beta gamma delta epsilon zeta",
            "eta theta iota kappa lambda mu",
        ),
        row(
            "alpha beta gamma delta epsilon",
            "zeta eta theta iota kappa lambda mu",
        ),
    ]
    .join("\n");
    std::fs::write(&input, format!("{body}\n")).expect("write rows");
    let out = dir.path().join("out");
    let report = data(&[&input], &out, &["--eval-fraction", "0"]);
    assert_sum(&report);
    assert_eq!(report["exact_duplicates"], 0, "{report}");
    assert_eq!(report["near_duplicates"], 0, "{report}");
    assert_eq!(report["written_train"], 6, "{report}");
}

#[test]
fn shared_template_and_context_rows_stay_and_heavy_near_dups_warn() {
    let dir = common::TempDir::new("data-prep-boilerplate");
    let vocab: Vec<String> = (0..150).map(word).collect();
    let mut state = 7u64;
    let mut next_words = |n: usize| -> String {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                vocab[(state >> 33) as usize % vocab.len()].as_str()
            })
            .collect::<Vec<_>>()
            .join(" ")
    };

    // Shared 100-word instruction + 15 unique words + sentence label: every row must stay.
    let inst = next_words(100);
    let c2_file = dir.path().join("c2.jsonl");
    let c2_lines: Vec<String> = (0..200)
        .map(|i| {
            let label = if i % 2 == 0 { "positive" } else { "negative" };
            row(
                &format!("{inst}\n\nReview: {}", next_words(15)),
                &format!("The sentiment of this review is {label}."),
            )
        })
        .collect();
    std::fs::write(&c2_file, format!("{}\n", c2_lines.join("\n"))).expect("write c2");
    let c2_rep = data(
        &[&c2_file],
        &dir.path().join("out-c2"),
        &["--eval-fraction", "0"],
    );
    assert_eq!(c2_rep["near_duplicates"], 0, "{c2_rep}");
    assert_eq!(c2_rep["written_train"], 200, "{c2_rep}");

    // Shared 300-word passage + unique questions + identical refusal: every row must stay.
    let ctx = next_words(300);
    let c5_file = dir.path().join("c5.jsonl");
    let c5_lines: Vec<String> = (0..120)
        .map(|_| {
            row(
                &format!("{ctx}\n\nQuestion: {}?", next_words(9)),
                "I do not know, the text does not say it.",
            )
        })
        .collect();
    std::fs::write(&c5_file, format!("{}\n", c5_lines.join("\n"))).expect("write c5");
    let c5_rep = data(
        &[&c5_file],
        &dir.path().join("out-c5"),
        &["--eval-fraction", "0"],
    );
    assert_eq!(c5_rep["near_duplicates"], 0, "{c5_rep}");
    assert_eq!(c5_rep["written_train"], 120, "{c5_rep}");

    // True near-duplicate pairs (1 word of 60 changed) are still caught and trigger stderr warning.
    let n1_file = dir.path().join("n1.jsonl");
    let mut n1_lines = Vec::new();
    for _ in 0..100 {
        let p = next_words(20);
        let r = next_words(60);
        let mut r2: Vec<&str> = r.split_whitespace().collect();
        let replacement = next_words(1);
        r2[30] = replacement.as_str();
        n1_lines.push(row(&p, &r));
        n1_lines.push(row(&p, &r2.join(" ")));
    }
    std::fs::write(&n1_file, format!("{}\n", n1_lines.join("\n"))).expect("write n1");
    let out_n1 = dir.path().join("out-n1");
    let run = ferrotensor(&[
        "data",
        s(&n1_file),
        "--out",
        s(&out_n1),
        "--eval-fraction",
        "0",
        "--json",
    ]);
    assert!(run.status.success(), "stderr: {}", text(&run.stderr));
    let n1_rep: serde_json::Value = serde_json::from_str(&text(&run.stdout)).expect("json");
    let found = n1_rep["exact_duplicates"].as_u64().expect("exact")
        + n1_rep["near_duplicates"].as_u64().expect("near");
    assert!(found >= 95, "expected >= 95 duplicates found, got {n1_rep}");
    let stderr = text(&run.stderr);
    assert!(
        stderr.contains("WARNING:")
            && stderr.contains("near duplicates")
            && stderr.contains("matched"),
        "expected loud stderr warning with example pair, got: {stderr:?}"
    );
}

#[test]
fn bucket_compares_all_rows_even_with_unrelated_middle_row() {
    let dir = common::TempDir::new("data-prep-bucket");
    let passage = "The river rises in the hills north of the town, runs through three villages \
                   and the old stone mill, passes under the arched bridge built by the monks, \
                   and reaches the sea at a wide estuary where fishing boats have moored for \
                   four hundred years.";
    let answer_a = "It rises in the hills north of the town and flows past the old mill under \
                    the stone bridge built by the monks before reaching the wide estuary.";
    let answer_b = "Completely unrelated reply about baking bread with flour, water, yeast, \
                    and salt until the crust turns golden brown inside a hot oven.";
    let answer_c = "It rises in the hills north of the town and flows past the old mill under \
                    the stone bridge built by the monks before reaching the broad estuary.";
    let input = dir.path().join("abc.jsonl");
    let body = [
        row(&format!("{passage} Question: trace the river?"), answer_a),
        row(&format!("{passage} Question: how to bake?"), answer_b),
        row(&format!("{passage} Question: trace the river?"), answer_c),
    ]
    .join("\n");
    std::fs::write(&input, format!("{body}\n")).expect("write abc");
    let out = dir.path().join("out");
    let report = data(&[&input], &out, &["--eval-fraction", "0"]);
    assert_eq!(report["near_duplicates"], 1, "{report}");
    assert_eq!(report["written_train"], 2, "{report}");
}

#[test]
fn split_keeps_rows_on_the_same_side_when_rows_are_added_or_removed() {
    let dir = common::TempDir::new("data-prep-split-stable");
    let full_rows: Vec<String> = (0..2000)
        .map(|i| {
            row(
                &format!("Prompt number {} {}", i, word(i)),
                &format!("Answer {} {}", i, word(i + 500)),
            )
        })
        .collect();
    let f1 = dir.path().join("full.jsonl");
    std::fs::write(&f1, format!("{}\n", full_rows.join("\n"))).expect("write full");
    let f2 = dir.path().join("subset.jsonl");
    std::fs::write(&f2, format!("{}\n", full_rows[200..].join("\n"))).expect("write subset");

    let out1 = dir.path().join("out1");
    let out2 = dir.path().join("out2");
    data(&[&f1], &out1, &["--eval-fraction", "0.1", "--seed", "7"]);
    data(&[&f2], &out2, &["--eval-fraction", "0.1", "--seed", "7"]);

    let side = |out: &Path, name: &str| -> BTreeSet<String> {
        std::fs::read_to_string(out.join(name))
            .expect("read split")
            .lines()
            .map(ToOwned::to_owned)
            .collect()
    };
    let e1 = side(&out1, "eval.jsonl");
    let t1 = side(&out1, "train.jsonl");
    let e2 = side(&out2, "eval.jsonl");
    let t2 = side(&out2, "train.jsonl");
    assert!(e1.is_disjoint(&t2), "eval rows moved to train");
    assert!(t1.is_disjoint(&e2), "train rows moved to eval");
    assert!(!e2.is_empty() && !t2.is_empty());
}

#[test]
fn folder_input_skips_hidden_symlink_loops_and_blank_json_and_refuses_nested_out() {
    let dir = common::TempDir::new("data-prep-folder");
    let input = dir.path().join("in");
    std::fs::create_dir_all(input.join("sub")).expect("mkdir");
    std::fs::create_dir_all(input.join(".hidden_dir")).expect("mkdir hidden");
    std::fs::write(
        input.join("a.jsonl"),
        format!("{}\n", row("first prompt", "first answer")),
    )
    .expect("write a");
    std::fs::write(
        input.join("sub/b.jsonl"),
        format!("{}\n", row("second prompt", "second answer")),
    )
    .expect("write b");
    std::fs::write(
        input.join(".hidden.jsonl"),
        format!("{}\n", row("secret", "row")),
    )
    .expect("write hidden");
    std::fs::write(
        input.join(".hidden_dir/x.jsonl"),
        format!("{}\n", row("h", "d")),
    )
    .expect("write hidden dir");
    std::fs::write(input.join("notes.md"), "# readme\n").expect("write md");
    std::fs::write(input.join("blank.json"), "  \n").expect("write blank json");
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(".", input.join("loop1")).expect("symlink 1");
        std::os::unix::fs::symlink(".", input.join("loop2")).expect("symlink 2");
    }

    // --out inside the input directory is refused before writing anything.
    let nested_out = input.join("out");
    let nested = ferrotensor(&["data", s(&input), "--out", s(&nested_out), "--json"]);
    assert_eq!(nested.status.code(), Some(2));
    assert!(text(&nested.stdout).contains("inside input directory"));
    assert!(!nested_out.exists());

    let out = dir.path().join("out");
    let report = data(&[&input], &out, &["--eval-fraction", "0"]);
    assert_eq!(report["rows_read"], 2, "{report}");
    assert_eq!(report["written_train"], 2, "{report}");
    let skipped = report["skipped_files"].as_array().expect("skipped_files");
    let has_skipped = |needle: &str, reason: &str| {
        skipped.iter().any(|s| {
            s["path"].as_str().is_some_and(|p| p.ends_with(needle))
                && s["reason"].as_str().is_some_and(|r| r.contains(reason))
        })
    };
    assert!(has_skipped(".hidden.jsonl", "hidden"), "{skipped:?}");
    assert!(has_skipped(".hidden_dir", "hidden"), "{skipped:?}");
    assert!(has_skipped("notes.md", "not .jsonl"), "{skipped:?}");
    assert!(has_skipped("blank.json", "empty .json"), "{skipped:?}");
    #[cfg(unix)]
    {
        assert!(has_skipped("loop1", "already visited"), "{skipped:?}");
        assert!(has_skipped("loop2", "already visited"), "{skipped:?}");
    }
}

#[test]
fn form_feed_max_chars_empty_instruction_and_diagnostics() {
    let dir = common::TempDir::new("data-prep-misc");
    // Form feed is accepted as whitespace; --max-chars drops long rows; empty instruction with
    // non-empty input is rejected in .json, .jsonl and .csv alike.
    let f = dir.path().join("rows.jsonl");
    std::fs::write(
        &f,
        format!(
            "{}\n{}\n{}\n{}\n",
            row("page 1\x0cpage 2", "ok"),
            row("short", "reply"),
            row(
                "this prompt is much longer than thirty characters",
                "response"
            ),
            serde_json::json!({"instruction": "", "input": "Paris is big.", "output": "yes"})
        ),
    )
    .expect("write rows");
    let out = dir.path().join("out");
    let report = data(&[&f], &out, &["--max-chars", "30", "--eval-fraction", "0"]);
    assert_eq!(report["invalid_reasons"]["broken_text"], 0, "{report}");
    assert_eq!(report["invalid_reasons"]["empty"], 1, "{report}");
    assert_eq!(report["too_long"], 1, "{report}");
    assert_eq!(report["dropped_length"], 1, "{report}");
    assert_eq!(report["written_train"], 2, "{report}");

    // Empty instruction with input in .json is refused as empty, matching .csv.
    let empty_inst_json = dir.path().join("empty_inst.json");
    std::fs::write(
        &empty_inst_json,
        serde_json::json!([{"instruction": "", "input": "Paris", "output": "yes"}]).to_string(),
    )
    .expect("write json");
    let run = ferrotensor(&[
        "data",
        s(&empty_inst_json),
        "--out",
        s(&dir.path().join("out-empty-inst")),
        "--json",
    ]);
    assert_eq!(run.status.code(), Some(2));
    assert!(
        text(&run.stdout).contains("empty: 1"),
        "{}",
        text(&run.stdout)
    );

    // Refuses when all kept rows go to eval (no empty training file).
    let one = dir.path().join("one.jsonl");
    std::fs::write(
        &one,
        format!("{}\n", row("single prompt", "single response")),
    )
    .expect("write one");
    let out_one = dir.path().join("out-one");
    let run_one = ferrotensor(&[
        "data",
        s(&one),
        "--out",
        s(&out_one),
        "--eval-fraction",
        "0.5",
        "--json",
    ]);
    assert_eq!(run_one.status.code(), Some(2));
    assert!(
        text(&run_one.stdout).contains("no row is left for training"),
        "{}",
        text(&run_one.stdout)
    );
    // With 1 row and default --eval-fraction (0.05 < 0.5), it stays in training.
    let one_rep = data(&[&one], &dir.path().join("out-one-ok"), &[]);
    assert_eq!(one_rep["written_train"], 1, "{one_rep}");
    assert_eq!(one_rep["written_eval"], 0, "{one_rep}");

    // Rich diagnostics when no row is left to write: multi-turn, unknown keys, UTF-16, JSON array.
    let chats = dir.path().join("chats.jsonl");
    let chat_line = serde_json::json!({"messages": [
        {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
        {"role": "user", "content": "c"}, {"role": "assistant", "content": "d"}
    ]})
    .to_string();
    std::fs::write(&chats, format!("{chat_line}\n{chat_line}\n")).expect("write chats");
    let r_chat = ferrotensor(&[
        "data",
        s(&chats),
        "--out",
        s(&dir.path().join("o-chat")),
        "--json",
    ]);
    assert_eq!(r_chat.status.code(), Some(2));
    let chat_err = text(&r_chat.stdout);
    assert!(
        chat_err.contains("long_conversation: 2") && chat_err.contains("chats.jsonl:1"),
        "{chat_err}"
    );

    let keys = dir.path().join("keys.jsonl");
    std::fs::write(&keys, "{\"question\": \"a\", \"answer\": \"b\"}\n").expect("write keys");
    let r_keys = ferrotensor(&[
        "data",
        s(&keys),
        "--out",
        s(&dir.path().join("o-keys")),
        "--json",
    ]);
    assert_eq!(r_keys.status.code(), Some(2));
    let keys_err = text(&r_keys.stdout);
    assert!(
        keys_err.contains("unknown_shape: 1") && keys_err.contains("prompt/response"),
        "{keys_err}"
    );

    let arr = dir.path().join("arr.jsonl");
    std::fs::write(&arr, format!("[{}]\n", row("a", "b"))).expect("write arr");
    let r_arr = ferrotensor(&[
        "data",
        s(&arr),
        "--out",
        s(&dir.path().join("o-arr")),
        "--json",
    ]);
    assert_eq!(r_arr.status.code(), Some(2));
    let arr_err = text(&r_arr.stdout);
    assert!(
        arr_err.contains("not_an_object: 1") && arr_err.contains(".json"),
        "{arr_err}"
    );

    let utf16 = dir.path().join("utf16.jsonl");
    let u16_bytes: Vec<u8> = [0xFFu8, 0xFE]
        .into_iter()
        .chain(row("hi", "there").encode_utf16().flat_map(u16::to_le_bytes))
        .collect();
    std::fs::write(&utf16, u16_bytes).expect("write utf16");
    let r_u16 = ferrotensor(&[
        "data",
        s(&utf16),
        "--out",
        s(&dir.path().join("o-u16")),
        "--json",
    ]);
    assert_eq!(r_u16.status.code(), Some(2));
    let u16_err = text(&r_u16.stdout);
    assert!(
        u16_err.contains("not_utf8") && u16_err.contains("UTF-8"),
        "{u16_err}"
    );
}

#[test]
fn small_template_groups_stay_while_true_near_duplicates_and_documents_dedup() {
    let dir = common::TempDir::new("data-prep-word-budget");
    let vocab: Vec<String> = (0..150).map(word).collect();
    let mut state = 19u64;
    let mut next_idx = |bound: usize| -> usize {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (state >> 33) as usize % bound
    };
    let mut next_words = |n: usize| -> String {
        (0..n)
            .map(|_| vocab[next_idx(vocab.len())].as_str())
            .collect::<Vec<_>>()
            .join(" ")
    };

    // c14: shared 100-word instruction across only 2, 3, 5, 10, or 40 rows, each with 15 unique
    // review words and a sentence sentiment reply. Every row must stay.
    for size in [2usize, 3, 5, 10, 40] {
        let mut lines = Vec::new();
        let groups = 240 / size;
        for g in 0..groups {
            let inst = next_words(100);
            for k in 0..size {
                let label = if (g + k) % 2 == 0 {
                    "positive"
                } else {
                    "negative"
                };
                lines.push(row(
                    &format!("{inst}\n\nReview: {}", next_words(15)),
                    &format!("The sentiment of this review is {label}."),
                ));
            }
        }
        let f = dir.path().join(format!("c14-{size}.jsonl"));
        std::fs::write(&f, format!("{}\n", lines.join("\n"))).expect("write c14");
        let rep = data(
            &[&f],
            &dir.path().join(format!("out-c14-{size}")),
            &["--eval-fraction", "0"],
        );
        assert_eq!(rep["near_duplicates"], 0, "size={size}: {rep}");
        assert_eq!(
            rep["written_train"].as_u64(),
            Some(lines.len() as u64),
            "size={size}: {rep}"
        );
    }

    // c6: 200 pairs behind one shared 100-word instruction, 1 of 60 own prompt words changed.
    let shared_inst = next_words(100);
    let mut c6_lines = Vec::new();
    for _ in 0..200 {
        let p = next_words(60);
        let r = next_words(25);
        let mut p2: Vec<&str> = p.split_whitespace().collect();
        let repl = next_words(1);
        p2[29] = repl.as_str();
        c6_lines.push(row(&format!("{shared_inst}\n\n{p}"), &r));
        c6_lines.push(row(&format!("{shared_inst}\n\n{}", p2.join(" ")), &r));
    }
    let c6_file = dir.path().join("c6.jsonl");
    std::fs::write(&c6_file, format!("{}\n", c6_lines.join("\n"))).expect("write c6");
    let c6_rep = data(
        &[&c6_file],
        &dir.path().join("out-c6"),
        &["--eval-fraction", "0"],
    );
    let c6_found = c6_rep["exact_duplicates"].as_u64().expect("exact")
        + c6_rep["near_duplicates"].as_u64().expect("near");
    assert!(
        c6_found >= 195,
        "expected >= 195 of 200 c6 pairs, got {c6_rep}"
    );

    // c7: 150 triples A, B (other answer), C (A with 1 of 60 response words changed).
    let mut c7_lines = Vec::new();
    for _ in 0..150 {
        let p = next_words(20);
        let r = next_words(60);
        let other = next_words(60);
        let mut r2: Vec<&str> = r.split_whitespace().collect();
        let repl = next_words(1);
        r2[25] = repl.as_str();
        c7_lines.push(row(&p, &r));
        c7_lines.push(row(&p, &other));
        c7_lines.push(row(&p, &r2.join(" ")));
    }
    let c7_file = dir.path().join("c7.jsonl");
    std::fs::write(&c7_file, format!("{}\n", c7_lines.join("\n"))).expect("write c7");
    let c7_rep = data(
        &[&c7_file],
        &dir.path().join("out-c7"),
        &["--eval-fraction", "0"],
    );
    let c7_found = c7_rep["exact_duplicates"].as_u64().expect("exact")
        + c7_rep["near_duplicates"].as_u64().expect("near");
    assert!(
        c7_found >= 145,
        "expected >= 145 of 150 c7 pairs, got {c7_rep}"
    );

    // c12: 100 plain documents of 300 words, each twice with 3 words changed -> all 100 found.
    let mut c12_lines = Vec::new();
    for _ in 0..100 {
        let doc = next_words(300);
        let mut d2: Vec<&str> = doc.split_whitespace().collect();
        let r1 = next_words(1);
        let r2 = next_words(1);
        let r3 = next_words(1);
        d2[50] = r1.as_str();
        d2[150] = r2.as_str();
        d2[250] = r3.as_str();
        c12_lines.push(serde_json::json!({"text": doc}).to_string());
        c12_lines.push(serde_json::json!({"text": d2.join(" ")}).to_string());
    }
    let c12_file = dir.path().join("c12.jsonl");
    std::fs::write(&c12_file, format!("{}\n", c12_lines.join("\n"))).expect("write c12");
    let c12_rep = data(
        &[&c12_file],
        &dir.path().join("out-c12"),
        &["--eval-fraction", "0"],
    );
    assert_eq!(c12_rep["near_duplicates"], 100, "{c12_rep}");
    assert_eq!(c12_rep["written_train"], 100, "{c12_rep}");
}

#[test]
fn high_multiplicity_near_duplicate_rows_are_found_without_collapsing_shared_context() {
    struct Rng(u64);
    impl Rng {
        fn idx(&mut self, bound: usize) -> usize {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            (self.0 >> 33) as usize % bound
        }
        fn words(&mut self, vocab: &[String], n: usize) -> String {
            (0..n)
                .map(|_| vocab[self.idx(vocab.len())].as_str())
                .collect::<Vec<_>>()
                .join(" ")
        }
        fn word_vec(&mut self, vocab: &[String], n: usize) -> Vec<String> {
            (0..n)
                .map(|_| vocab[self.idx(vocab.len())].clone())
                .collect()
        }
        fn shuffle<T>(&mut self, items: &mut [T]) {
            for i in (1..items.len()).rev() {
                let j = self.idx(i + 1);
                items.swap(i, j);
            }
        }
    }

    let dir = common::TempDir::new("data-prep-e1");
    let vocab: Vec<String> = (0..150).map(word).collect();
    let mut rng = Rng(11);

    // e1 with 8 and 40 copies: every row repeated `size` times with 1 random word of 80 changed
    // in the prompt. Must find at least 95% of the expected duplicates in both cases.
    for size in [8usize, 40] {
        let groups = 1200 / size;
        let mut lines = Vec::with_capacity(groups * size);
        for _ in 0..groups {
            let p = rng.word_vec(&vocab, 80);
            let r = rng.words(&vocab, 40);
            for _ in 0..size {
                let mut copy = p.clone();
                let pos = rng.idx(copy.len());
                copy[pos] = vocab[rng.idx(vocab.len())].clone();
                lines.push(row(&copy.join(" "), &r));
            }
        }
        rng.shuffle(&mut lines);
        let expected = lines.len() - groups;
        let f = dir.path().join(format!("e1-{size}.jsonl"));
        std::fs::write(&f, format!("{}\n", lines.join("\n"))).expect("write e1");
        let rep = data(
            &[&f],
            &dir.path().join(format!("out-e1-{size}")),
            &["--eval-fraction", "0"],
        );
        let found = rep["exact_duplicates"].as_u64().expect("exact")
            + rep["near_duplicates"].as_u64().expect("near");
        assert!(
            found * 100 >= expected as u64 * 95,
            "e1 size={size}: expected >= 95% of {expected}, got found={found} ({rep})"
        );
    }

    // d3c shape: 40 copies per row with 1 random word of 40 changed in the response.
    let mut d3c_lines = Vec::with_capacity(20 * 40);
    for _ in 0..20 {
        let p = rng.words(&vocab, 80);
        let r = rng.word_vec(&vocab, 40);
        for _ in 0..40 {
            let mut copy = r.clone();
            let pos = rng.idx(copy.len());
            copy[pos] = vocab[rng.idx(vocab.len())].clone();
            d3c_lines.push(row(&p, &copy.join(" ")));
        }
    }
    rng.shuffle(&mut d3c_lines);
    let d3c_expected = (20 * 39) as u64;
    let d3c_file = dir.path().join("d3c.jsonl");
    std::fs::write(&d3c_file, format!("{}\n", d3c_lines.join("\n"))).expect("write d3c");
    let d3c_rep = data(
        &[&d3c_file],
        &dir.path().join("out-d3c"),
        &["--eval-fraction", "0"],
    );
    let d3c_found = d3c_rep["exact_duplicates"].as_u64().expect("exact")
        + d3c_rep["near_duplicates"].as_u64().expect("near");
    assert!(
        d3c_found * 100 >= d3c_expected * 95,
        "d3c: expected >= 95% of {d3c_expected}, got found={d3c_found} ({d3c_rep})"
    );

    // Mixed file: 80 distinct questions on one 300-word passage with the same refusal stay intact,
    // while 40 near-duplicate copies of one question on that same passage collapse to 1.
    let ctx = rng.word_vec(&vocab, 300);
    let ctx_str = ctx.join(" ");
    let refusal = "It is not stated in the text, so I cannot say.";
    let mut mixed_lines = Vec::with_capacity(120);
    for _ in 0..80 {
        mixed_lines.push(row(
            &format!("{ctx_str}\n\nQuestion: {}?", rng.words(&vocab, 9)),
            refusal,
        ));
    }
    let dup_q = rng.words(&vocab, 9);
    for _ in 0..40 {
        let mut copy = ctx.clone();
        let pos = rng.idx(copy.len());
        copy[pos] = vocab[rng.idx(vocab.len())].clone();
        mixed_lines.push(row(
            &format!("{}\n\nQuestion: {dup_q}?", copy.join(" ")),
            refusal,
        ));
    }
    let mixed_file = dir.path().join("mixed.jsonl");
    std::fs::write(&mixed_file, format!("{}\n", mixed_lines.join("\n"))).expect("write mixed");
    let mixed_rep = data(
        &[&mixed_file],
        &dir.path().join("out-mixed"),
        &["--eval-fraction", "0"],
    );
    let kept = mixed_rep["written_train"].as_u64().expect("written_train");
    assert!(
        (81..=82).contains(&kept),
        "mixed: expected 80 distinct + 1 collapsed copy (81..=82), got {mixed_rep}"
    );
}
