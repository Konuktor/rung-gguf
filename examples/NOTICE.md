# Attribution and changes

The demonstration data in the repository and separate release asset comes from the following Apache 2.0 model releases. The license is reproduced in APACHE-2.0.txt.

- [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) by HuggingFaceTB, [GGUF by bartowski](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c). Modified representation in smollm2-q4-to-q5.rung, a lossless delta between Q4_K_M and Q5_K_M. The complete models are excluded.
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) by the Qwen team, [GGUF by bartowski](https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/tree/8911e8a47f92bac19d6f5c64a2e2095bd2f7d031). The first 32 rows of blk.14.attn_q.weight were excerpted from Q4_K_M and Q5_K_M files, wrapped in new minimal GGUF containers and used to produce rows.rung. These fixtures are test data only. The browser report embeds rows-q4.gguf and rows.rung.
- The browser decoder includes [fzstd 0.1.1](https://github.com/101arrowz/fzstd), licensed under MIT. See browser/LICENSE-fzstd and the HTML credits.
