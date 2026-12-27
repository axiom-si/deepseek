# AXIOM DeepSeek-style LLM Project

A compact, trainable DeepSeek-style decoder-only language model implemented in AXIOM on top of
the BCL Tensor/Transformer/Json/Nlp libraries. The project is an algorithmic reproduction: it
keeps the defining components while staying small enough to train from scratch in pure AXIOM.

## Architecture

- Token embedding `[vocab, d_model]`, tied output head (no untied LM weight matrix).
- Fixed sinusoidal position embeddings added to token embeddings.
- Causal multi-head self-attention with pre-attention RMSNorm and causal mask.
- DeepSeek-style MoE feed-forward block for every layer:
  - shared SwiGLU expert always active;
  - router logits `x * W_router`, sigmoid scores, deterministic top-k selection, normalized gates;
  - `top_k` routed SwiGLU experts selected per token;
  - residual connection around attention and MoE.
- Final RMSNorm and softmax cross-entropy language-model loss.
- KV cache incremental inference: each layer caches projected K/V `[max_seq, d_model]`;
  `deepseek_forward_with_cache` and `deepseek_generate` reuse the cache for every generated token.
- Full backpropagation through time from scratch: tied head, final RMSNorm, each attention layer
  (Q/K/V/out projections, softmax and causal scores), SwiGLU expert weights, shared expert,
  MoE router and token embeddings. Optimization is full-batch SGD.

Model tuple: `(params, vocab, d_model, n_layers, heads, n_experts, top_k, d_ff, max_seq)`.
Parameter layout is documented at the top of `src/deepseek_model.axm`.

## Building

```bash
axc build deepseek/src/Deepseek.axproj
```

Outputs `deepseek/src/bin/Axiom.Deepseek.{ll,obj,lib,h}`.

## Main APIs

- Construction: `deepseek_model_init(vocab, d_model, n_layers, heads, n_experts, top_k, d_ff, max_seq, seed)` and config accessors (`deepseek_vocab_size`, `deepseek_d_model`, `deepseek_layers`, `deepseek_heads`, `deepseek_experts`, `deepseek_top_k`, `deepseek_d_ff`, `deepseek_max_seq`).
- Forward/loss: `deepseek_forward_logits`, `deepseek_forward_cache`, `deepseek_loss`, `deepseek_predict_ids`.
- KV cache/generation: `deepseek_kv_cache_new`, `deepseek_forward_with_cache`, `deepseek_generate`.
- From-scratch training: `deepseek_train_step(model, input_ids, target_ids, lr)` and `deepseek_fit(model, input_ids, target_ids, epochs, lr)`.
- Text helpers: `deepseek_complete_text(model, tokenizer, prompt, max_new_tokens)` decodes only the generated suffix; `deepseek_fit_text(model, tokenizer, text, seq_len, epochs, lr)` encodes text with `Axiom.BCL.Nlp`, splits non-overlapping next-token windows and trains the model from scratch.
- Function calling / agent:
  - `deepseek_format_tool_call(name, arguments)` produces
    `<tool_call>{"name":"...","arguments":"..."}</tool_call>`.
  - `deepseek_parse_tool_call(response) -> (Opt (Tuple Str Str))` parses JSON tool calls.
  - `deepseek_tool_calc(expr)`, `deepseek_default_tool(name, arguments)` provide built-in
    `calc` (recursive-descent arithmetic), `echo`, `length`, `reverse`, and unknown-tool fallback.
  - `deepseek_chat_prompt(system, user)` builds a simple system/user/assistant prompt.
  - `deepseek_agent_loop(prompt, handler, generator, max_steps)` runs a callback-based ReAct-style
    loop: call generator, parse optional tool call, execute handler(name, arguments), append
    `<tool_result>...</tool_result>` context, repeat until final text or step limit.
  - `deepseek_agent_run(model, tokenizer, prompt, handler, max_steps, max_new_tokens)` wires the
    model generator and Axiom.BCL.Nlp tokenizer into the same loop.

Typical usage:

```lisp
(let ((m (deepseek_model_init 128815 64 2 4 8 2 128 64 42)))
  (let ((m1 (deepseek_fit m input_ids target_ids 20 0.1)))
    (deepseek_agent_run m1 tok prompt deepseek_default_tool 4 64)))
```

The defaults are small for fast tests; scale `vocab`, `d_model`, `n_layers`, `n_experts`, `d_ff`,
sequence length and training data as needed. A model trained from scratch must learn the
`<tool_call>...</tool_call>` JSON protocol from its training data; the agent loop and parser do not
require any external orchestration framework.

## Tests

```bash
axc audit test/Valid/DeepseekAudit/DeepseekAudit.axproj
```

The DebugAudit suite checks MoE top-k routing, forward logits and KV-cache equivalence,
from-scratch training lowering loss and predicting the next token, tool call formatting/parsing,
built-in tools, callback agent loop and model/tokenizer agent integration.
