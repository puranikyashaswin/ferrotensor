#!/usr/bin/env python3
"""Write a tiny random XLM-RoBERTa encoder and its Hugging Face transformers outputs.

The model is `XLMRobertaModel` from transformers without the pooling layer:
learned absolute positions that start at `pad_token_id + 1`, a single
token-type row, post-norm layers with biased attention and feed-forward
projections, GELU and a LayerNorm epsilon of 1e-5. Every LayerNorm weight and
bias and every linear bias is set to a seeded random value, because the
default init (weights 1, biases 0) would hide a missing bias or two swapped
weights. The linear weights and the three embedding tables are redrawn at a
larger scale, since the default init (std 0.02) leaves attention and the token
content too weak to test. The token-type row and the padding rows of the word
and position tables get nonzero values too; transformers zeroes the padding
rows at init, and a loader that skips them would then pass by accident. The
tables keep the layout transformers stores them in.

The batch has four rows of real length 12, 7, 3 and 1, padded on the right with
the padding id. A second pass runs row 0 alone, with no padding, so that a test
can show that padding does not change a row.

The script also trains nothing and downloads nothing: it builds a Unigram
tokenizer by hand with the `tokenizers` library, in the XLM-RoBERTa layout (ids
0 to 3 are `<s>`, `<pad>`, `</s>`, `<unk>`; a Metaspace pre-tokenizer; the
`<s> $A </s>` template) over exactly the 120 rows of the model's vocabulary.
Five fixed texts are encoded with truncation at `TEXT_MAX_LENGTH` and no
padding, and the model runs on those ids as one padded batch. This part comes
after every random draw, so the tensors above keep their bytes.

Seven more texts hold whitespace: two that are only whitespace, and others
with spaces, a tab or an ideographic space at the ends or in runs. Their ids
and vectors come from `transformers.AutoTokenizer` on the saved folder, which
loads the XLM-RoBERTa class and splits on whitespace before Metaspace, so a
space at either end gives no piece. The `tokenizers` library alone, with the
Metaspace of `tokenizer.json`, gives an extra `\u2581` there; the script asserts
that the two routes differ, so that the cases prove something.

Usage (torch, transformers and safetensors installed):

    python scripts/gen_xlmr_fixture.py OUT_DIR

Output:
    OUT_DIR/config.json            the config, as save_pretrained writes it
    OUT_DIR/model.safetensors      the weights, as save_pretrained writes them
    OUT_DIR/reference.safetensors  `input_ids`, `attention_mask`, `position_ids`
                                   (int64 [4, 12]), `embedding_output`,
                                   `hidden_state_1`, `hidden_state_2` (f32
                                   [4, 12, 32]), `cls`, `cls_normalized` (f32
                                   [4, 32]), `single_input_ids` (int64 [1, 12])
                                   `single_cls_normalized` (f32 [1, 32]),
                                   `text_cls_normalized` (f32 [5, 32]) and
                                   `whitespace_cls_normalized` (f32 [7, 32])
    OUT_DIR/tokenizer.json         the Unigram tokenizer
    OUT_DIR/tokenizer_cases.json   `max_length`, `texts`, `ids` and `truncated`
                                   of the five texts, from `tokenizers`
    OUT_DIR/whitespace_cases.json  `max_length`, `texts`, `ids` and `truncated`
                                   of the seven whitespace texts, from
                                   `transformers.AutoTokenizer`
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Regex, Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import AutoTokenizer, XLMRobertaConfig, XLMRobertaModel

SEED = 0
VOCAB = 120
HIDDEN = 32
LAYERS = 2
HEADS = 4
FFN = 64
MAX_POSITIONS = 66
PAD, BOS, EOS = 1, 0, 2

# Real token count of each row, counting the start and end tokens.
LENGTHS = [12, 7, 3, 1]
WIDTH = max(LENGTHS)

UNK = 3
TEXT_MAX_LENGTH = 8
# Fixed texts, none empty. The third holds a character outside the vocabulary
# and the fifth is longer than TEXT_MAX_LENGTH tokens.
TEXTS = [
    "hello world",
    "the cat sat on the mat",
    "the cat \u2603 sat",
    "a",
    "the dog runs fast and the cat sat on the mat in the day",
]
# Texts with whitespace. Two are only whitespace (a space, a tab) and a third is
# one ideographic space, which NFKC turns into a space; "hello " and "  the   cat
# sat " have spaces at the ends and in runs; the rest are plain.
WHITESPACE_TEXTS = [
    "hello world",
    " ",
    "hello ",
    "  the   cat  sat ",
    "\t",
    "\u3000",
    "the cat",
]


def uniform(shape: tuple[int, ...] | torch.Size, scale: float, generator: torch.Generator) -> torch.Tensor:
    return (torch.rand(shape, generator=generator) * 2 - 1) * scale


def build_model(generator: torch.Generator) -> XLMRobertaModel:
    config = XLMRobertaConfig(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        intermediate_size=FFN,
        max_position_embeddings=MAX_POSITIONS,
        type_vocab_size=1,
        pad_token_id=PAD,
        bos_token_id=BOS,
        eos_token_id=EOS,
        hidden_act="gelu",
        layer_norm_eps=1e-5,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        # The eager path is the plain softmax(QK^T / sqrt(d) + mask) V reference.
        attn_implementation="eager",
    )
    model = XLMRobertaModel(config, add_pooling_layer=False).to(torch.float32)

    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.weight.copy_(1 + uniform(module.weight.shape, 0.25, generator))
                module.bias.copy_(uniform(module.bias.shape, 0.5, generator))
            elif isinstance(module, torch.nn.Linear):
                assert module.bias is not None, f"{name} has no bias"
                # The default weights (normal, std 0.02) are so small that attention
                # barely moves a token and two rows of one start token look alike.
                module.weight.copy_(uniform(module.weight.shape, 0.3, generator))
                module.bias.copy_(uniform(module.bias.shape, 0.5, generator))
        emb = model.embeddings
        # The default tables are as small as the weights; they are redrawn at the
        # scale of the token-type row so that the token and position still count.
        # Row `PAD` is zero at init (padding_idx); a nonzero row makes a wrongly
        # placed padding position or a skipped padding token show in the output.
        for table in (emb.word_embeddings, emb.position_embeddings, emb.token_type_embeddings):
            table.weight.copy_(uniform(table.weight.shape, 0.5, generator))
    return model.eval()


def make_inputs(generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = []
    for length in LENGTHS:
        # Length 1 is the start token alone; otherwise the row ends with the end token.
        ids = [BOS]
        if length > 1:
            middle = torch.randint(3, VOCAB, (length - 2,), generator=generator).tolist()
            ids += middle + [EOS]
        rows.append(ids + [PAD] * (WIDTH - length))
    input_ids = torch.tensor(rows, dtype=torch.int64)
    attention_mask = torch.tensor([[1] * n + [0] * (WIDTH - n) for n in LENGTHS], dtype=torch.int64)
    # The RoBERTa rule: positions count from PAD + 1 over real tokens, and padding stays at PAD.
    position_ids = torch.cumsum(attention_mask, dim=1) * attention_mask + PAD
    return input_ids, attention_mask, position_ids


def unigram_pieces() -> list[tuple[str, float]]:
    """The 120 pieces of the tiny vocabulary, with fixed and distinct scores."""
    letters = "abcdefghijklmnopqrstuvwxyz"
    words = [
        "the", "cat", "sat", "on", "mat", "hello", "world", "dog", "runs", "fast",
        "and", "in", "day", "is", "to", "of", "it", "good", "he", "she", "we", "you",
        "run", "sit", "big", "red", "sun", "man", "are", "was", "not", "for", "with",
        "that", "this",
    ]  # fmt: skip
    suffixes = ["ing", "er", "ed", "th", "an", "en", "ou", "ll", "he", "re", "at", "es", "st", "ly"]
    names = ["<s>", "<pad>", "</s>", "<unk>"]
    names += list(letters) + ["\u2581"] + ["\u2581" + c for c in letters]
    names += [str(d) for d in range(10)] + [".", ",", "?", "!"]
    names += ["\u2581" + w for w in words] + suffixes
    assert len(names) == VOCAB, f"{len(names)} pieces, the model has {VOCAB} rows"
    assert len(set(names)) == VOCAB, "a piece is listed twice"
    pieces = []
    for i, name in enumerate(names):
        if i < 4:
            score = 0.0
        elif len(name.lstrip("\u2581")) <= 1:
            score = -10.0 - 0.01 * i
        else:
            score = -2.0 - 0.01 * i
        pieces.append((name, score))
    return pieces


def build_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(models.Unigram(unigram_pieces(), unk_id=UNK))
    tokenizer.normalizer = normalizers.NFKC()
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="always")
    tokenizer.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        special_tokens=[("<s>", BOS), ("</s>", EOS)],
    )
    tokenizer.add_special_tokens(["<s>", "<pad>", "</s>", "<unk>"])
    assert [tokenizer.token_to_id(t) for t in ("<s>", "<pad>", "</s>", "<unk>")] == [BOS, PAD, EOS, UNK]
    assert tokenizer.get_vocab_size() == VOCAB
    return tokenizer


def text_cases(tokenizer: Tokenizer, model: XLMRobertaModel) -> tuple[dict, torch.Tensor]:
    """Ids of the fixed texts with truncation and no padding, and their normalised vectors."""
    tokenizer.no_padding()
    tokenizer.enable_truncation(max_length=TEXT_MAX_LENGTH)
    encodings = tokenizer.encode_batch(TEXTS, add_special_tokens=True)
    ids = [e.ids for e in encodings]
    truncated = [len(e.overflowing) > 0 for e in encodings]
    unk_rows = [i for i, row in enumerate(ids) if UNK in row]
    # The cases must cover what the Rust test is meant to prove.
    assert unk_rows == [2], f"the unknown character shows in rows {unk_rows}"
    assert truncated == [False, False, False, False, True], truncated
    assert all(row[0] == BOS and row[-1] == EOS and len(row) <= TEXT_MAX_LENGTH for row in ids)
    assert len({len(row) for row in ids}) >= 3, "the texts need different lengths"
    assert max(max(row) for row in ids) < VOCAB

    width = max(len(row) for row in ids)
    input_ids = torch.tensor([row + [PAD] * (width - len(row)) for row in ids], dtype=torch.int64)
    mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in ids], dtype=torch.int64)
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=mask)
        vectors = torch.nn.functional.normalize(out.last_hidden_state[:, 0], p=2, dim=-1)
        # Each text alone must give the same vector as in the batch.
        for i, row in enumerate(ids):
            one = torch.tensor([row], dtype=torch.int64)
            alone = model(input_ids=one, attention_mask=torch.ones_like(one))
            alone = torch.nn.functional.normalize(alone.last_hidden_state[:, 0], p=2, dim=-1)
            drift = (alone[0] - vectors[i]).abs().max().item()
            assert drift < 1e-6, f"text {i}: padding changed the vector by {drift}"
    cases = {"max_length": TEXT_MAX_LENGTH, "texts": TEXTS, "ids": ids, "truncated": truncated}
    return cases, vectors


def whitespace_cases(out: Path, tokenizer: Tokenizer, model: XLMRobertaModel) -> tuple[dict, torch.Tensor]:
    """Ids and normalised vectors of WHITESPACE_TEXTS, from the XLM-RoBERTa tokenizer class.

    `out` must hold config.json and tokenizer.json already.
    """
    hf = AutoTokenizer.from_pretrained(out)
    assert type(hf).__name__ == "XLMRobertaTokenizer", type(hf)
    encoded = hf(WHITESPACE_TEXTS, truncation=True, max_length=TEXT_MAX_LENGTH, padding=False)
    ids = [list(row) for row in encoded["input_ids"]]
    truncated = [False] * len(ids)
    assert all(len(hf(t, add_special_tokens=False)["input_ids"]) + 2 <= TEXT_MAX_LENGTH for t in WHITESPACE_TEXTS)
    # The two whitespace-only texts and the lone ideographic space give a bare
    # start and end token, and the text with no whitespace at its ends is as it is.
    assert ids[1] == ids[4] == ids[5] == [BOS, EOS], ids
    assert ids[2] == [BOS, tokenizer.token_to_id("\u2581hello"), EOS], ids
    assert all(row[0] == BOS and row[-1] == EOS for row in ids)
    # The library alone, with the Metaspace of the file, keeps the space at the
    # end as a piece of its own; the cases are only worth having if the routes differ.
    tokenizer.no_padding()
    tokenizer.no_truncation()
    raw = [e.ids for e in tokenizer.encode_batch(WHITESPACE_TEXTS, add_special_tokens=True)]
    assert raw[2] != ids[2] and raw[1] != ids[1], "the tokenizers library gives the same ids"

    width = max(len(row) for row in ids)
    input_ids = torch.tensor([row + [PAD] * (width - len(row)) for row in ids], dtype=torch.int64)
    mask = torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in ids], dtype=torch.int64)
    with torch.no_grad():
        vectors = torch.nn.functional.normalize(
            model(input_ids=input_ids, attention_mask=mask).last_hidden_state[:, 0], p=2, dim=-1
        )
        for i, row in enumerate(ids):
            one = torch.tensor([row], dtype=torch.int64)
            alone = model(input_ids=one, attention_mask=torch.ones_like(one)).last_hidden_state[:, 0]
            alone = torch.nn.functional.normalize(alone, p=2, dim=-1)
            drift = (alone[0] - vectors[i]).abs().max().item()
            assert drift < 1e-6, f"whitespace text {i}: padding changed the vector by {drift}"
    cases = {"max_length": TEXT_MAX_LENGTH, "texts": WHITESPACE_TEXTS, "ids": ids, "truncated": truncated}
    return cases, vectors


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: gen_xlmr_fixture.py OUT_DIR")
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)

    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    model = build_model(generator)
    input_ids, attention_mask, position_ids = make_inputs(generator)

    assert input_ids.shape == (len(LENGTHS), WIDTH)
    assert int(input_ids[input_ids != PAD].min()) >= 0 and int(input_ids.max()) < VOCAB
    assert int(position_ids.max()) < MAX_POSITIONS

    with torch.no_grad():
        result = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        hidden = result.hidden_states
        assert len(hidden) == LAYERS + 1
        # The embedding module run alone, with the positions computed above, must
        # give what the model used for itself, so the rule above is the model's rule.
        embedding_output = model.embeddings(input_ids=input_ids, position_ids=position_ids)
        torch.testing.assert_close(hidden[0], embedding_output, rtol=0, atol=0)
        torch.testing.assert_close(result.last_hidden_state, hidden[LAYERS], rtol=0, atol=0)

        cls = result.last_hidden_state[:, 0]
        cls_normalized = torch.nn.functional.normalize(cls, p=2, dim=-1)

        # Row 0 alone, with no padding at all. It is a copy because safetensors
        # refuses two tensors that share storage.
        single_ids = input_ids[:1].clone()
        single = model(input_ids=single_ids, attention_mask=torch.ones_like(single_ids))
        single_cls_normalized = torch.nn.functional.normalize(single.last_hidden_state[:, 0], p=2, dim=-1)

    drift = (cls_normalized[0] - single_cls_normalized[0]).abs().max().item()
    assert drift < 1e-6, f"padding changed row 0 by {drift}"
    # Two rows must not collapse to the same vector, or the fixture proves nothing.
    assert (cls_normalized[0] - cls_normalized[1]).abs().max() > 1e-3

    # After every random draw above, so the tensors keep their bytes.
    tokenizer = build_tokenizer()
    cases, text_vectors = text_cases(tokenizer, model)

    model.save_pretrained(out, safe_serialization=True)
    tokenizer.no_truncation()
    tokenizer.save(str(out / "tokenizer.json"))
    (out / "tokenizer_cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=True) + "\n")
    # Needs config.json and tokenizer.json in `out`, so it follows both saves.
    space_cases, space_vectors = whitespace_cases(out, tokenizer, model)
    (out / "whitespace_cases.json").write_text(json.dumps(space_cases, indent=2, ensure_ascii=True) + "\n")
    reference = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "embedding_output": embedding_output,
        "hidden_state_1": hidden[1],
        "hidden_state_2": hidden[2],
        "cls": cls,
        "cls_normalized": cls_normalized,
        "single_input_ids": single_ids,
        "single_cls_normalized": single_cls_normalized,
        "text_cls_normalized": text_vectors,
        "whitespace_cls_normalized": space_vectors,
    }
    save_file({k: v.detach().contiguous() for k, v in reference.items()}, out / "reference.safetensors")
    print(f"wrote {out}: padding drift on row 0 {drift:.2e}, hidden |max| {hidden[2].abs().max().item():.3f}")


if __name__ == "__main__":
    main()
