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
                                   and `single_cls_normalized` (f32 [1, 32])
"""

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import XLMRobertaConfig, XLMRobertaModel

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

    model.save_pretrained(out, safe_serialization=True)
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
    }
    save_file({k: v.detach().contiguous() for k, v in reference.items()}, out / "reference.safetensors")
    print(f"wrote {out}: padding drift on row 0 {drift:.2e}, hidden |max| {hidden[2].abs().max().item():.3f}")


if __name__ == "__main__":
    main()
