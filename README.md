# AXIOM DeepSeek-V3-style LLM Project

A compact, trainable DeepSeek-V3-style decoder-only language model implemented in AXIOM on top of
the BCL Tensor/Transformer/Json/Nlp libraries. It is an algorithmic reproduction: every defining
component of DeepSeek-V3 is implemented with configurable small dimensions so it can be trained
from scratch in pure AXIOM.

## Architecture

- Token embedding `[vocab, d_model]` and **untied** LM head `[vocab, d_model]` (`tie_word_embeddings=False`).
- **MLA (Multi-head Latent Attention)**: KV compressed to `d_c = max(2, d_model/2)` per token;
  query latent `[heads, d_c]` + query RoPE `[heads, d_r]`; attention score
  `(q_C·c_KV + q_R·k_R)/sqrt(d_c + d_r)` with causal mask; `W_o` maps `[heads*d_c] -> d_model`.
- **Decoupled RoPE**: precomputed frozen `[max_seq, d_r]` cos/sin tables (`10000^(-2i/d_r)`),
  applied only to `q_R` and `k_R`, not to the compressed KV latent.
- Pre-RMSNorm for attention and MoE, post-residual final RMSNorm.
- DeepSeek-V3 MoE feed-forward block for every layer:
  - always-on shared SwiGLU expert (`d_ff`), plus `top_k` fine-grained routed experts (`d_ff/2`);
  - router logits `x * W_router`, sigmoid scores, **aux-loss-free correction bias** added only
    during top-k selection, normalized gates `g = s / Σ s`;
  - per-token learnable scaling factor `γ` on MoE output;
  - complementary sequence-level auxiliary loss (`α = 0.0001`);
  - router bias updated monotonically from expert load counts after each optimizer step.
- **MTP (depth-1 multi-token prediction)**: concatenates final hidden `h_t` with `E(t_{t+1})`,
  projects and runs a causal transformer + SwiGLU block to predict `t_{t+2}` with `λ = 0.3`;
  `deepseek_generate_speculative` drafts with MTP and verifies with the main model.
- From-scratch BPTT with finite-difference-verified analytic gradients (MLA, decoupled RoPE inverse,
  SwiGLU `dSiLU/dg = s(1+g(1-s))`, `1/S` normalized router Jacobian, aux loss, MTP).
- **AdamW** (`β1=0.9, β2=0.95, wd=0.1`), global gradient norm clipping at 1.0, warmup + cosine
  schedule, weight-decay exclusion for norm/bias/γ/frozen tensors. Legacy full-batch SGD entry
  points are preserved for API compatibility.
- **In-place MLA KV cache** (`[max_seq, d_c]` + `[max_seq, d_r]` per layer): O(L*s*(d_c+d_r))
  append writes, no full-table copy. Callers must use a fresh `deepseek_kv_cache_new` cache per
  sequence; old cache snapshots are mutated in place.
- Total (never-panicking) tool-call parser supporting both legacy `<tool_call>{...}</tool_call>` and
  DeepSeek-R1 full-width special-token format; decimal calculator returning `"error: ..."` strings;
  bounded context windows in the agent loop.

Model tuple: `(params, vocab, d_model, n_layers, heads, n_experts, top_k, d_ff, max_seq)`.
Parameter layout is documented at the top of `src/deepseek_model.axm`.

## Building

```bash
axc build deepseek/src/Deepseek.axproj
```

Outputs `deepseek/src/bin/Axiom.Deepseek.{ll,obj,lib,h}`.

## Main APIs

- Construction: `deepseek_model_init(vocab, d_model, n_layers, heads, n_experts, top_k, d_ff, max_seq, seed)`
  (`d_model` divisible by 4 and `d_model/heads` even), config accessors (`deepseek_vocab_size`,
  `deepseek_d_model`, `deepseek_layers`, `deepseek_heads`, `deepseek_experts`, `deepseek_top_k`,
  `deepseek_d_ff`, `deepseek_max_seq`, `deepseek_dc`, `deepseek_dr`, `deepseek_stride`,
  `deepseek_final_idx`, `deepseek_lm_head_idx`, `deepseek_mtp_idx`), `deepseek_param`.
- Forward/loss: `deepseek_forward_logits`, `deepseek_forward_cache`, `deepseek_layer_forward`,
  `deepseek_moe_compute`, `deepseek_loss`, `deepseek_predict_ids`, `deepseek_expert_load_histogram`.
- KV cache/generation: `deepseek_kv_cache_new`, `deepseek_forward_with_cache`,
  `deepseek_forward_with_cache_detail`, `deepseek_generate`, `deepseek_window_ids`,
  `deepseek_mtp_forward`, `deepseek_mtp_logits`, `deepseek_mtp_draft`, `deepseek_generate_speculative`.
- From-scratch training: `deepseek_objective`, `deepseek_gradients`, `deepseek_optimizer_new`,
  `deepseek_train_step_adamw`, `deepseek_fit_adam` (V3 recipe); `deepseek_train_step`, `deepseek_fit`
  (legacy SGD entry points).
- Text helpers: `deepseek_complete_text`, `deepseek_fit_text`, `deepseek_fit_text_adam`.
- Function calling / agent:
  - `deepseek_format_tool_call` / `deepseek_parse_tool_call` (legacy protocol, also accepts R1);
  - `deepseek_r1_format_tool_call` / `deepseek_r1_parse_tool_call` (DeepSeek-R1 full-width
    `<｜tool▁calls▁begin｜>` / `<｜tool▁call▁begin｜>` / `<function=...>` / triple-quoted JSON);
  - `deepseek_tool_calc`, `deepseek_default_tool`, `deepseek_chat_prompt`;
  - `deepseek_agent_loop`, `deepseek_agent_run` with bounded context and total parsing.

Typical usage:

```lisp
(let ((m (deepseek_model_init 128815 64 2 4 8 2 128 64 42)))
  (let ((m1 (deepseek_fit_adam m input_ids target_ids 20 0.0003)))
    (deepseek_agent_run m1 tok prompt deepseek_default_tool 4 64)))
```

The defaults are small for fast tests; scale `vocab`, `d_model`, `n_layers`, `n_experts`, `d_ff`,
sequence length and training data as needed. A model trained from scratch must learn the
tool-call protocol from its training data; the agent loop and parsers do not require any external
orchestration framework.

## Tests

```bash
axc audit test/Valid/DeepseekAudit/DeepseekAudit.axproj
```

The DebugAudit suite checks MoE top-k routing and MLA KV-cache equivalence, greedy/MTP speculative
generation equality, from-scratch training lowering loss and predicting the next token, finite-
difference numerical gradients for all parameter blocks (P0/P1 regression guard), AdamW and expert
load balance, tool-call formatting/parsing (legacy, R1, malformed JSON), decimal/error-safe built-in
tools, and the callback/model-driven agent loops.
