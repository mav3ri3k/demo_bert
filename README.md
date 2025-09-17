# demo-bert

CPU-friendly playground for experimenting with BERT embedding arithmetic.

## Quickstart

```bash
uv venv
source .venv/bin/activate
uv pip install --upgrade pip
uv pip install -e .
```

This project pins `torch==2.2.2`, the last version compatible with the target laptop, and
`numpy<2` to avoid ABI mismatches seen with many prebuilt CPU wheels. We enforce `safetensors`
checkpoints to avoid the `torch.load` vulnerability affecting earlier Torch releases. Choose models
that ship safetensors files or upgrade Torch to ≥2.6 if you need to load legacy `.bin` weights.

## Run the Interactive Analogy Demo

```bash
uv run main.py --top-k 3
```

The CLI loads `prajjwal1/bert-tiny` (safetensors) and launches an interactive Rich prompt. Enter
analogies using a compact expression syntax such as `king - man + animal`. The tool parses positive
and negative bags, composes their embeddings, searches the candidate pool, and prints the top three
matches with colored tables. Enter `quit` at any prompt to exit or supply extra candidate words on
the fly.

Example session (colors omitted):

```text
BERT Bag-of-Words Analogy Demo
Enter analogy expression (e.g. king - man + animal): king - man + woman
Extra candidate words to include (optional):
# | Token  | Cosine
1 | queen  | 0.8120
2 | princess | 0.6954
3 | duchess | 0.6421
```

By default, the candidate pool pulls the top 5,000 English words from the `wordfreq` dictionary.
Use `--default-size` to change the dictionary sample, `--model` to try other Hugging Face
checkpoints, and `--candidates` to seed a custom candidate list (comma or space separated).

## Project Layout

- `main.py` – CLI entry point that forwards to the packaged demo.
- `demo_bert/embedder.py` – wraps model loading and pooling to create sentence embeddings.
- `demo_bert/analogy.py` – bag-of-words vector arithmetic utilities.
- `demo_bert/cli.py` – interactive Rich-based command-line experience.
- `tests/` – create pytest suites mirroring the package layout (not yet populated).

## Development Notes

- Add dependencies with `uv add <package>`; dev extras can live under `[project.optional-dependencies]`.
- Prefer `logging` over `print` in new modules so the CLI can expose verbosity flags.
- Cache the Hugging Face model locally by running the CLI once while online.
