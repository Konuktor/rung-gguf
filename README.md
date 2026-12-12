# Rung · GGUF upgrade patches

**[Try the browser demo](https://konuktor.github.io/rung-gguf/)** · [Hugging Face Space](https://huggingface.co/spaces/Konuktor92/rung-gguf) · [Reproduce the benchmark](#run-locally) · [Report another pair](https://github.com/Konuktor/rung-gguf/issues/new)

An existing Qwen2.5-0.5B Q4_K_M file plus a **135.06 MB** patch reproduced the publisher’s **522.19 MB** Q5_K_M file byte for byte. A Zstandard patch against the same base took **325.29 MB**.

Already have an exact Q4_K_M file? Rebuild its publisher's Q5_K_M or Q8_0 variant with a smaller patch. The output is an ordinary GGUF. A publisher needs both original quantizations to create a patch. The recipient needs the matching base and the patch. The original floating-point checkpoint is unnecessary.

You can also open `docs/index.html` locally after downloading this repository. The chart is based on three full-file experiments. “Verify locally” runs an independent JavaScript decoder on 32 real Qwen2.5-7B attention rows. Only the Q4 fixture and its patch are embedded. The code reconstructs a tiny Q5 GGUF and checks its SHA-256 against a constant. The included fragments cannot be run as a model. Web Crypto is required. An offline file opened directly in Chromium was tested.

## Measured transfer sizes

Decimal MB. The recipient already has the base in the last three columns. Q4 and Q5 refer to Q4_K_M and Q5_K_M. Q8 means Q8_0. Sources include mixed block types.

| File pair | Target | Zstd patch | Rung | Reduction vs target |
|---|---:|---:|---:|---:|
| Qwen2.5-0.5B-Instruct Q4 → Q5 | 522.19 | 325.29 | 135.06 | 74.14% |
| SmolLM2-135M-Instruct Q4 → Q5 | 112.10 | 68.30 | 28.10 | 74.93% |
| SmolLM2-135M-Instruct Q4 → Q8 | 144.81 | 106.72 | 52.12 | 64.01% |

All three outputs matched the published file digests from the pinned [Qwen](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) and [SmolLM2](https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/tree/09816acd5d99df7be770d85ea30822623dab342c) repositories. [Raw logs](results/) include byte counts, checksums and single-run timings. [sources.json](sources.json) lists exact URLs. Compare the reported digests to upstream for independent verification.

For Qwen, 189.29 MB were identical tensors. Changed tensors totaling 326.95 MB needed 133.37 MB of prediction data. A simple tensor copy and compression baseline took 327.06 MB. The Zstd comparator used the same base as Rung with the CLI at level 5, single-threaded. Both patch formats were decoded and the outputs checked. The comparison is with a specific configuration of one general-purpose patcher.

**Starting from zero?** The 491.40 MB Q4 plus the 135.06 MB patch costs 626.46 MB, about 20% more than downloading the 522.19 MB Q5 directly. A user who wants only Q5 should get it directly. Rung does not reduce the final model's memory requirements. It requires free space for the new file. Bandwidth gains do not imply faster end-to-end installation on a fast connection. A complete 7B run is still outstanding.

## Run locally

Tested on Linux x86-64 with Python 3.12 and a filesystem supporting hard links. After dependencies are installed the fixture test needs no network.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python rung.py apply examples/rows-q4.gguf examples/rows.rung reconstructed.gguf
cmp reconstructed.gguf examples/rows-q5.gguf
```

The [v0.1.0 release](https://github.com/Konuktor/rung-gguf/releases/tag/v0.1.0) has a separate `rung-smollm2-q4-to-q5.zip` asset. Extract its 28,103,104-byte `smollm2-q4-to-q5.rung` into the repository root. Supply the exact matching base as s4.gguf. If needed this command downloads the 105.45 MB base. Run from the repository root with unused output filenames.

```sh
curl -fL --no-clobber 'https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/09816acd5d99df7be770d85ea30822623dab342c/SmolLM2-135M-Instruct-Q4_K_M.gguf' -o s4.gguf
python rung.py apply s4.gguf smollm2-q4-to-q5.rung smollm2-q5.gguf
```

Expected final digest is 731d0c9cf598dada9712242ceddcca88aa0502fc8f9b8f773917df9f9113463a. Existing outputs are never overwritten.

### Produce your own patch

```sh
python rung.py pack base.gguf target.gguf upgrade.rung
python rung.py apply base.gguf upgrade.rung rebuilt.gguf
cmp target.gguf rebuilt.gguf
python bench.py base.gguf target.gguf
```

Only the last command needs the Zstandard CLI. It generates and verifies two patches in a temporary directory. Check free disk and memory first. The general patch comparator in this harness targets the sizes in the table. For larger models run pack and apply first. The Python implementation maps GGUF files and processes blocks in groups of up to 1,048,576 weights. The GGUF parser can still use substantial memory for tokenizer metadata. Peak RSS has not been benchmarked. Use trusted inputs and independently check the published target checksum.

### Reproduce the 7B sample

```sh
python sample7b.py
```

This downloads the header regions and three pairs of matrices from [bartowski's Qwen2.5-7B-Instruct](https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/tree/8911e8a47f92bac19d6f5c64a2e2095bd2f7d031) using curl range requests. Layers 0, 14 and 27 each gave an 8,830,976-byte Q5_K attention query matrix. Payload plus record bytes were 3,839,317, 3,930,031 and 4,038,963. These partial measurements exclude container overhead and give no whole-model estimate. See [sample data](results/sample7b.json). The offline demo takes the first 32 rows of layer 14 only. To regenerate the fixtures in a fresh copy use make_fixtures.py, pack the two fixture files into rows.rung, then run python browser/build.py.

## How the patch works

1. Parse the two GGUFs using the Python reader from [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/master/gguf-py). Match tensors by name and shape. Preserve the target header, metadata, padding and order.
2. Copy exact matches from their original base offsets. For supported changed blocks, transmit the target scales, minima and other block metadata.
3. Dequantize the source values and use the target scale to predict their integer codes. Subtract predictions modulo 256. Compress the metadata and residuals with Zstandard. Default to compressed literal records or XOR where prediction is unavailable.
4. Recreate the exact target codes, including all packing bits. Check the base hash and final SHA-256 before placing the output. The browser proof implements just the Q4_K → Q5_K path for its fixed fixture. It contains no generic file upload.

The prediction step uses deterministic arithmetic. Support is experimental for little-endian single-file GGUF with common source formats and Q5_K, Q5_1, Q6_K or Q8_0 target blocks. An unrelated pair can yield a patch larger than the full target. A distributor should always offer the cheaper route. Library versions, platform rounding, parser behavior and distribution overhead deserve further testing.

## Help test a larger model

Have a matching pair of public 7B or 8B GGUF files from the same checkpoint? Run the pack, apply and cmp commands above. [Share the result](https://github.com/Konuktor/rung-gguf/issues/new) with the model URLs and revisions, both quantization names, patch and target sizes in bytes, CPU, elapsed time and whether the digests matched. Failed cases are useful. Please omit personal paths and private weights.

## Related approaches

[Progressive transmission](https://arxiv.org/abs/2110.00916) and [multi-precision representations](https://arxiv.org/abs/2611.34402) explore staged precision. [ggufpacker](https://github.com/theadamdanielsson/ggufpacker) stores a source and recipes for regenerating quantizations. Rung tests the case where the client already owns a particular published low-bit file and needs an exact, independently published higher-precision one. No priority claim is made.

[Data attribution and licenses](examples/NOTICE.md) cover included third-party artifacts. No separate license has been selected for the original project code.

## Development note

This experimental implementation and the initial benchmark harness were created with AI assistance. The reported byte counts are from local runs. Independent replications are welcome.
