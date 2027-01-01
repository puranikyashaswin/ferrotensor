#!/usr/bin/env bash
# Ferrotensor - check on a clean Linux or macOS machine that the README path works:
# clone, build, GPU check, LoRA fine-tune, generate, merge and GGUF export.
#
#   scripts/verify_clean_env.sh                    # the newest release tag
#   scripts/verify_clean_env.sh --ref develop
#   scripts/verify_clean_env.sh --source . --out report.json
#
# Everything it makes goes into one new temporary folder: the cargo and Hugging
# Face homes, the build, the clone and the model. It installs nothing and uses
# no sudo. Exit code 0 when no step failed, 1 when one did, 2 for a bad option
# or a missing program. Works with bash 3.2.
set -euo pipefail

repo_url=https://github.com/puranikyashaswin/ferrotensor.git
model_repo=HuggingFaceTB/SmolLM2-135M-Instruct
model_files=(config.json generation_config.json model.safetensors
    special_tokens_map.json tokenizer.json tokenizer_config.json)

usage() {
    cat <<'EOF'
usage: scripts/verify_clean_env.sh [options]

  --ref REF          branch, tag or commit to test (default: the newest release
                     tag, or HEAD with --source)
  --source DIR       test the tracked files of this git checkout, do not clone
  --model DIR        use this SmolLM2-135M-Instruct folder, do not download
  --revision REV     model revision to download (default: main)
  --model-sha256 H   expected sha256 of model.safetensors; without it the
                     sha256 is printed and not compared
  --steps N          training steps (default: 20)
  --cargo-home DIR   use this cargo home and its cache (default: a new one)
  --allow-software   accept a software GPU (llvmpipe, lavapipe, WARP)
  --out FILE         write the report as JSON
  --keep             keep the temporary folder
  --help             this text

LLAMA_SERVER names llama.cpp's llama-server for the GGUF check (default: the one
on PATH). The check also needs python3. Without them it is counted as skipped.
EOF
}

die() {
    echo "error: $*" >&2
    exit 2
}

ref="" source_dir="" given_model="" revision=main expected_sha="" steps=20
given_cargo_home="" allow_software=0 out_file="" keep=0

while [ $# -gt 0 ]; do
    case "$1" in
        --help | -h)
            usage
            exit 0
            ;;
        --allow-software)
            allow_software=1
            shift
            continue
            ;;
        --keep)
            keep=1
            shift
            continue
            ;;
        --ref | --source | --model | --revision | --model-sha256 | --steps | --cargo-home | --out)
            [ $# -ge 2 ] && [ -n "$2" ] || die "$1 needs a value"
            ;;
        *) die "unknown option $1 (--help lists them)" ;;
    esac
    case "$1" in
        --ref) ref=$2 ;;
        --source) source_dir=$(cd "$2" 2>/dev/null && pwd) || die "--source: no folder $2" ;;
        --model) given_model=$(cd "$2" 2>/dev/null && pwd) || die "--model: no folder $2" ;;
        --revision) revision=$2 ;;
        --model-sha256) expected_sha=$(printf '%s' "$2" | tr 'A-F' 'a-f') ;;
        --steps) steps=$2 ;;
        --cargo-home) given_cargo_home=$(cd "$2" 2>/dev/null && pwd) || die "--cargo-home: no folder $2" ;;
        --out)
            out_dir=$(cd "$(dirname "$2")" 2>/dev/null && pwd) || die "--out: no folder for $2"
            out_file=$out_dir/$(basename "$2")
            [ ! -d "$out_file" ] || die "--out: $2 is a folder"
            ;;
    esac
    shift 2
done

[[ "$steps" =~ ^[1-9][0-9]*$ ]] || die "--steps needs a number above 0"
[ -z "$expected_sha" ] || [[ "$expected_sha" =~ ^[0-9a-f]{64}$ ]] ||
    die "--model-sha256 needs 64 hex digits"

needed=(git cargo rustc cc tar awk tr mktemp uname id date getconf)
[ -n "$given_model" ] || needed+=(hf)
missing=()
for program in "${needed[@]}"; do
    command -v "$program" >/dev/null 2>&1 || missing+=("$program")
done
command -v sha256sum >/dev/null 2>&1 || command -v shasum >/dev/null 2>&1 ||
    missing+=("sha256sum or shasum")
if [ ${#missing[@]} -gt 0 ]; then
    for program in "${missing[@]}"; do
        echo "missing program: $program" >&2
    done
    exit 2
fi

home_dir=${HOME:-}
[ "$home_dir" != / ] || home_dir=""
user_name=$(id -un)
host_name=$(uname -n)

# Replaces the home path, the user name and the host name, so that the output
# can be pasted into a bug report.
scrub() {
    SCRUB_HOME=$home_dir SCRUB_USER=$user_name SCRUB_HOST=$host_name awk '
        function swap(line, from, to, word,    out, at, before, after) {
            if (from == "") return line
            out = ""
            while ((at = index(line, from)) > 0) {
                before = at > 1 ? substr(line, at - 1, 1) : substr(out, length(out), 1)
                after = substr(line, at + length(from), 1)
                if (word && (before ~ /[A-Za-z0-9_]/ || after ~ /[A-Za-z0-9_]/))
                    out = out substr(line, 1, at + length(from) - 1)
                else
                    out = out substr(line, 1, at - 1) to
                line = substr(line, at + length(from))
            }
            return out line
        }
        BEGIN {
            host = ENVIRON["SCRUB_HOST"]
            short_host = host
            sub(/\..*/, "", short_host)
        }
        {
            line = swap($0, ENVIRON["SCRUB_HOME"], "<home>", 0)
            line = swap(line, host, "<host>", 1)
            line = swap(line, short_host, "<host>", 1)
            print swap(line, ENVIRON["SCRUB_USER"], "<user>", 1)
            fflush()
        }'
}

work=""
cleanup() {
    [ -n "$work" ] || return 0
    if [ "$keep" = 1 ]; then
        echo "kept: $work" | scrub >&2
    else
        rm -rf "$work"
    fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

work=$(mktemp -d "${TMPDIR:-/tmp}/ferrotensor-verify.XXXXXX")
work=$(cd "$work" && pwd)
state=$work/state
src=$work/src
mkdir "$state" "$src" "$work/cargo" "$work/target" "$work/hf" "$work/cache" "$work/data"

# Nothing from an earlier build, download or tuning run is read.
export CARGO_HOME=${given_cargo_home:-$work/cargo}
export CARGO_TARGET_DIR=$work/target
export HF_HOME=$work/hf HF_HUB_CACHE=$work/hf/hub HF_XET_CACHE=$work/hf/xet
export XDG_CACHE_HOME=$work/cache
export FERROTENSOR_AUTOTUNE_CACHE=$work/cache/autotune.txt
export FERROTENSOR_CALIBRATE_CACHE=$work/cache/calibrate.txt
unset CARGO_BUILD_TARGET RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER

bin=$work/target/release/ferrotensor
model=${given_model:-$work/model}
adapter=$work/run/lora_adapters.safetensors
merged=$work/merged
gguf=$work/model.gguf

# The step functions run in a subshell, so they hand values on as files.
put() { printf '%s' "$2" >"$state/$1"; }
get() { if [ -f "$state/$1" ]; then cat "$state/$1"; fi; }

fail() {
    echo "error: $*"
    put note "$*"
    exit 1
}

skip() {
    echo "skipped: $*"
    put skip "$*"
}

# The value of one key in a pretty-printed --json object.
json_value() {
    awk -v key="\"$2\": " '(at = index($0, key)) {
        value = substr($0, at + length(key))
        sub(/,$/, "", value)
        print value
        exit
    }' "$1"
}

is_number() { [[ "$1" =~ ^-?[0-9]+(\.[0-9]+)?([eE][-+]?[0-9]+)?$ ]]; }

# Runs `ferrotensor` with its JSON object in a file, and shows the object.
ferrotensor_json() {
    local file=$1 code=0
    shift
    "$bin" "$@" --json >"$file" || code=$?
    cat "$file"
    return "$code"
}

step_machine() {
    local system processor="" memory
    if [ "$(uname -s)" = Darwin ]; then
        system="macOS $(sw_vers -productVersion), $(uname -s) $(uname -r) $(uname -m)"
        processor=$(sysctl -n machdep.cpu.brand_string)
        memory=$(($(sysctl -n hw.memsize) / 1048576))
    else
        system="$(uname -s) $(uname -r) $(uname -m)"
        if [ -r /etc/os-release ]; then
            system="$(. /etc/os-release && echo "${PRETTY_NAME:-}"), $system"
        fi
        processor=$(awk -F': ' '/^model name/ { print $2; exit }' /proc/cpuinfo)
        # Arm kernels give no model name.
        if [ -z "$processor" ] && command -v lscpu >/dev/null 2>&1; then
            processor=$(LC_ALL=C lscpu | awk -F': +' '/^Model name/ && !seen { print $2; seen = 1 }')
        fi
        memory=$(awk '/^MemTotal:/ { print int($2 / 1024) }' /proc/meminfo)
    fi
    put system "$system"
    put processor "${processor:-$(uname -m)}"
    put cores "$(getconf _NPROCESSORS_ONLN)"
    put memory "$memory"
    put rustc "$(rustc --version)"
    echo "system:    $system"
    echo "processor: $(get processor), $(get cores) cores"
    echo "memory:    $memory MiB"
    echo "compiler:  $(get rustc)"
}

step_source() {
    local rev commit
    if [ -n "$source_dir" ]; then
        rev=${ref:-HEAD}
        commit=$(git -C "$source_dir" rev-parse --verify -q "$rev^{commit}") ||
            fail "the source folder has no commit $rev"
        if [ -n "$(git -C "$source_dir" status --porcelain)" ]; then
            put note "changes that are not committed were left out"
            echo "note: the source folder has changes that are not committed; they are not tested"
        fi
        git -C "$source_dir" archive --format=tar "$commit" | tar -x -f - -C "$src"
    else
        git clone --quiet "$repo_url" "$src"
        rev=${ref:-$(git -C "$src" tag --list 'v*' --sort=-v:refname |
            awk '/^v[0-9]+\.[0-9]+\.[0-9]+$/ && !seen { print; seen = 1 }')}
        [ -n "$rev" ] || fail "the repository has no release tag"
        commit=$(git -C "$src" rev-parse --verify -q "$rev^{commit}") ||
            commit=$(git -C "$src" rev-parse --verify -q "origin/$rev^{commit}") ||
            fail "the repository has no commit $rev"
        git -C "$src" checkout --quiet --detach "$commit"
    fi
    put ref "$rev"
    put commit "$commit"
    echo "testing $rev at $commit"
}

step_build() {
    cd "$src"
    cargo build --release --locked -p ferrotensor-cli
}

step_info_check() {
    local flags=()
    [ "$allow_software" = 0 ] || flags=(--allow-software)
    ferrotensor_json "$state/info.json" info --check ${flags[@]+"${flags[@]}"}
}

step_download() {
    if [ -n "$given_model" ]; then
        skip "a model folder was given"
        return
    fi
    hf download "$model_repo" "${model_files[@]}" --revision "$revision" --local-dir "$model"
    if [[ "$revision" =~ ^[0-9a-f]{40}$ ]]; then
        put note "revision $revision"
    else
        put note "revision $revision, which can move; no commit is pinned"
    fi
}

step_sha256() {
    local sum
    [ -f "$model/model.safetensors" ] || fail "the model folder has no model.safetensors"
    if command -v sha256sum >/dev/null 2>&1; then
        sum=$(sha256sum "$model/model.safetensors")
    else
        sum=$(shasum -a 256 "$model/model.safetensors")
    fi
    sum=${sum%% *}
    put sha256 "$sum"
    echo "sha256 of model.safetensors: $sum"
    if [ -z "$expected_sha" ]; then
        skip "computed $sum, not compared, no --model-sha256 was given"
    elif [ "$sum" != "$expected_sha" ]; then
        fail "computed $sum, expected $expected_sha"
    else
        put note "$sum, as expected"
    fi
}

step_train() {
    local a b before after
    # Every answer has one form, so a few steps lower the loss on sums that
    # are not in the training rows.
    for a in 2 3 4 5 6 7 8 9; do
        for b in 11 13 15 17; do
            printf '{"prompt": "Add %d and %d.", "response": "The sum of %d and %d is %d."}\n' \
                "$a" "$b" "$a" "$b" $((a + b))
        done
    done >"$work/data/train.jsonl"
    for a in 2 3 4 5 6 7 8 9; do
        b=$((a + 20))
        printf '{"prompt": "Add %d and %d.", "response": "The sum of %d and %d is %d."}\n' \
            "$a" "$b" "$a" "$b" $((a + b))
    done >"$work/data/val.jsonl"

    ferrotensor_json "$state/train.json" finetune --model "$model" \
        --data "$work/data/train.jsonl" --eval-data "$work/data/val.jsonl" \
        --out "$work/run" --seq-len 128 --max-steps "$steps" --epochs "$steps" \
        --lr 1e-3 --warmup-steps 2 --log-every 1
    before=$(json_value "$state/train.json" eval_loss_before)
    after=$(json_value "$state/train.json" eval_loss_after)
    put loss_before "$before"
    put loss_after "$after"
    is_number "$before" && is_number "$after" || fail "no held-out loss: before $before, after $after"
    awk -v a="$after" -v b="$before" 'BEGIN { exit !(a + 0 < b + 0) }' ||
        fail "the held-out loss did not fall: $before to $after"
    [ -f "$adapter" ] || fail "no adapter was written"
    put note "held-out loss $before to $after in $steps steps"
}

step_generate() {
    local run first second
    for run in 1 2; do
        ferrotensor_json "$state/generate$run.json" generate --model "$model" --lora "$adapter" \
            --prompt "Add 40 and 2." --temperature 0 --max-new-tokens 24
    done
    first=$(json_value "$state/generate1.json" text)
    second=$(json_value "$state/generate2.json" text)
    [ -n "$first" ] && [ "$first" != '""' ] || fail "the reply is empty"
    [ "$first" = "$second" ] || fail "two greedy replies differ"
}

step_merge() {
    local with_adapter merged_loss
    ferrotensor_json "$state/merge.json" merge --model "$model" --lora "$adapter" --out "$merged"
    ferrotensor_json "$state/eval_adapter.json" eval --model "$model" --lora "$adapter" \
        --data "$work/data/val.jsonl" --seq-len 128
    ferrotensor_json "$state/eval_merged.json" eval --model "$merged" \
        --data "$work/data/val.jsonl" --seq-len 128
    with_adapter=$(json_value "$state/eval_adapter.json" loss)
    merged_loss=$(json_value "$state/eval_merged.json" loss)
    put loss_adapter "$with_adapter"
    put loss_merged "$merged_loss"
    is_number "$with_adapter" && is_number "$merged_loss" ||
        fail "no loss: adapter $with_adapter, merged $merged_loss"
    awk -v a="$with_adapter" -v b="$merged_loss" \
        'BEGIN { d = a - b; if (d < 0) d = -d; exit !(d <= 0.02) }' ||
        fail "merged loss $merged_loss is over 0.02 from $with_adapter with the adapter"
    put note "loss $with_adapter with the adapter, $merged_loss merged"
}

step_export_gguf() {
    ferrotensor_json "$state/export.json" export-gguf --model "$merged" --out "$gguf"
    [ -s "$gguf" ] || fail "no GGUF file was written"
}

step_check_gguf() {
    local llama
    llama=${LLAMA_SERVER:-$(command -v llama-server || true)}
    if [ -z "$llama" ]; then
        skip "no llama.cpp"
    elif ! command -v python3 >/dev/null 2>&1; then
        skip "no python3"
    else
        python3 "$src/scripts/check_gguf.py" "$merged" "$gguf" --llama-server "$llama"
    fi
}

names=() results=() codes=() times=() notes=()
passed=0 failed=0 skipped=0 not_run=0

run_step() {
    local name=$1 start=$SECONDS code=null result note=""
    if [ "$failed" -gt 0 ]; then
        result="not run"
        not_run=$((not_run + 1))
    else
        printf '\n== %s\n' "$name"
        rm -f "$state/skip" "$state/note"
        # errexit holds inside the subshell only when it is not part of a test.
        set +e
        (
            set -e
            "step_${name//-/_}"
        ) 2>&1 | scrub
        code=${PIPESTATUS[0]}
        set -e
        note=$(get note)
        if [ "$code" -ne 0 ]; then
            result=failed
            failed=$((failed + 1))
        elif [ -f "$state/skip" ]; then
            result=skipped
            note=$(get skip)
            skipped=$((skipped + 1))
        else
            result=passed
            passed=$((passed + 1))
        fi
    fi
    names+=("$name")
    results+=("$result")
    codes+=("$code")
    times+=($((SECONDS - start)))
    notes+=("$note")
}

for step in machine source build info-check download sha256 train generate merge \
    export-gguf check-gguf; do
    run_step "$step"
done

outcome=passed
[ "$failed" = 0 ] || outcome=failed

print_report() {
    local i code gpu=""
    echo
    echo "system:    $(get system)"
    echo "processor: $(get processor), $(get cores) cores"
    echo "memory:    $(get memory) MiB"
    if [ -f "$state/info.json" ]; then
        gpu=$(awk '
            function text(line) { sub(/^[^:]*: "/, "", line); sub(/",?$/, "", line); return line }
            /"name":/ { name = text($0) }
            /"backend":/ { backend = text($0) }
            /"device_type":/ { kind = text($0) }
            /"selected": true/ { found = 1 }
            found && /^ *},?$/ { print name " (" kind ", " backend ")"; exit }' "$state/info.json")
    fi
    echo "GPU:       ${gpu:-not read}"
    [ -z "$(get commit)" ] || echo "source:    $(get ref) at $(get commit)"
    [ -z "$given_cargo_home" ] || echo "cargo:     a given cargo home with its cache, not a new one"
    echo
    printf '%-12s %-8s %4s %8s  %s\n' step result exit seconds note
    for ((i = 0; i < ${#names[@]}; i++)); do
        code=${codes[$i]}
        [ "$code" != null ] && [ "${results[$i]}" != skipped ] || code=-
        printf '%-12s %-8s %4s %8s  %s\n' \
            "${names[$i]}" "${results[$i]}" "$code" "${times[$i]}" "${notes[$i]}"
    done
    echo
    echo "$outcome: $passed passed, $failed failed, $skipped skipped, $not_run not run"
}

json_string() {
    printf '"'
    printf '%s' "$1" | tr '\n\t\r' '   ' | awk '{ gsub(/\\/, "&&"); gsub(/"/, "\\\""); printf "%s", $0 }'
    printf '"'
}

# A number that was measured, else null.
json_number() { if is_number "$1"; then printf '%s' "$1"; else printf 'null'; fi; }

json_text() { if [ -n "$1" ]; then json_string "$1"; else printf 'null'; fi; }

print_json_report() {
    local i code sha_compared=false model_from=download cargo_home=new software=false
    [ -z "$expected_sha" ] || [ -z "$(get sha256)" ] || sha_compared=true
    if [ -n "$given_model" ]; then model_from="given folder"; fi
    [ -z "$given_cargo_home" ] || cargo_home=given
    [ "$allow_software" = 0 ] || software=true
    printf '{\n  "result": "%s",\n' "$outcome"
    printf '  "machine": {"system": %s, "processor": %s, "cores": %s, "memory_mib": %s},\n' \
        "$(json_text "$(get system)")" "$(json_text "$(get processor)")" \
        "$(json_number "$(get cores)")" "$(json_number "$(get memory)")"
    printf '  "rustc": %s,\n  "cargo_home": "%s",\n  "allow_software": %s,\n' \
        "$(json_text "$(get rustc)")" "$cargo_home" "$software"
    printf '  "source": {"ref": %s, "commit": %s},\n' \
        "$(json_text "$(get ref)")" "$(json_text "$(get commit)")"
    printf '  "model": {"from": "%s", "revision": %s, "weights_sha256": %s, "sha256_compared": %s},\n' \
        "$model_from" "$(if [ -z "$given_model" ]; then json_string "$revision"; else printf null; fi)" \
        "$(json_text "$(get sha256)")" "$sha_compared"
    printf '  "training": {"steps": %s, "eval_loss_before": %s, "eval_loss_after": %s},\n' \
        "$steps" "$(json_number "$(get loss_before)")" "$(json_number "$(get loss_after)")"
    printf '  "merge": {"loss_with_adapter": %s, "loss_merged": %s},\n' \
        "$(json_number "$(get loss_adapter)")" "$(json_number "$(get loss_merged)")"
    printf '  "steps": [\n'
    for ((i = 0; i < ${#names[@]}; i++)); do
        code=${codes[$i]}
        [ "${results[$i]}" != skipped ] || code=null
        printf '    {"name": "%s", "result": "%s", "exit_code": %s, "seconds": %s, "note": %s}' \
            "${names[$i]}" "${results[$i]}" "$code" "${times[$i]}" "$(json_text "${notes[$i]}")"
        [ "$i" = $((${#names[@]} - 1)) ] || printf ','
        printf '\n'
    done
    printf '  ],\n  "info": '
    if [ -s "$state/info.json" ]; then cat "$state/info.json"; else echo null; fi
    printf '}\n'
}

print_report | scrub
if [ -n "$out_file" ]; then
    print_json_report | scrub >"$out_file"
fi
[ "$failed" = 0 ]
