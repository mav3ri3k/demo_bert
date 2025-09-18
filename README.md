# demo-bert

CPU-friendly playground for experimenting with BERT embedding arithmetic.

## Quickstart
Please install [uv](https://docs.astral.sh/uv/)

```bash
uv sync
uv run main.py
```

The CLI loads `prajjwal1/bert-tiny` (safetensors) and launches an interactive Rich prompt. Enter
analogies using a compact expression syntax such as `king - man + animal`. The tool parses positive
and negative bags, composes their embeddings, searches the candidate pool, and prints the top three
matches with colored tables. Enter `quit` at any prompt to exit or supply extra candidate words on
the fly. Type `/verbose` at any prompt to toggle the detailed panels on or off.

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

> [!info]
> When running for the first time, demo may take some time to load while it downloads the required model weights.

By default, the candidate pool pulls the top 10,000 English words from the `wordfreq` dictionary.
Use `--default-size` to change the dictionary sample, `--model` to try other Hugging Face
checkpoints, and `--candidates` to seed a custom candidate list (comma or space separated).
Pass `--verbose` to see step-by-step Rich panels that visualize token parsing, embedding norms,
the composed analogy vector, and the embeddings of the top matches before the ranking table
appears.

## Project Layout

- `main.py` – CLI entry point that forwards to the packaged demo.
- `demo_bert/embedder.py` – wraps model loading and pooling to create sentence embeddings.
- `demo_bert/analogy.py` – bag-of-words vector arithmetic utilities.
- `demo_bert/cli.py` – interactive Rich-based command-line experience.
- `tests/` – create pytest suites mirroring the package layout (not yet populated).
