"""Interactive bag-of-words analogy demo with colorful Rich output."""

from __future__ import annotations

import argparse
from typing import Iterable, Sequence, List, Tuple

import torch
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich import box
from wordfreq import top_n_list

from .analogy import AnalogyRunner
from .embedder import BertEmbedder

EXIT_WORDS = {"quit", "exit", "q"}
DEFAULT_CANDIDATE_LIMIT = 10000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive BERT bag-of-words analogy explorer.")
    parser.add_argument(
        "--model",
        default="prajjwal1/bert-tiny",
        # default="prajjwal1/bert-small",
        help="Hugging Face model id to load (defaults to a tiny CPU-friendly BERT)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of nearest tokens to display for each analogy (default: 3).",
    )
    parser.add_argument(
        "--candidates",
        help=(
            "Comma or space separated candidate words. Overrides dictionary defaults when provided."
        ),
    )
    parser.add_argument(
        "--default-size",
        type=int,
        default=DEFAULT_CANDIDATE_LIMIT,
        help="Number of words to pull from the frequency dictionary when no candidates are passed.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print embedding lifecycle details.",
    )
    return parser


def run_demo(
    model_name: str,
    top_k: int,
    verbose: bool,
    candidate_source: str | None,
    default_size: int,
) -> None:
    console = Console()
    console.print(Panel.fit("BERT Bag-of-Words Analogy Demo", style="bold green"))
    console.print(
        "Type [bold yellow]quit[/] to exit at any prompt. "
        "Words are treated as an unordered bag. Toggle verbosity with [bold cyan]/verbose[/]."
    )

    verbose_active = verbose
    if verbose_active:
        console.print(f"[cyan]Loading model:[/] {model_name}")
    embedder = BertEmbedder(model_name=model_name)

    if candidate_source:
        candidates = parse_word_list(candidate_source)
        if not candidates:
            console.print(
                "[yellow]No valid candidates supplied; falling back to dictionary defaults.[/]"
            )
            candidates = load_default_candidates(default_size)
    else:
        candidates = load_default_candidates(default_size)

    console.print(
        (
            f"Using [bold]{len(candidates)}[/] candidate words. "
            "Add more later by entering them when prompted."
        ),
        style="cyan",
    )
    runner = AnalogyRunner(embedder=embedder, candidate_pool=candidates)

    while True:
        expression, verbose_active, exited = prompt_with_commands(
            console,
            "[bold cyan]Enter analogy expression (e.g. king - man + animal)[/]",
            verbose_active,
            allow_empty=False,
        )
        if exited:
            break
        try:
            positive, negative = parse_expression(expression)
        except ValueError as error:
            console.print(f"[red]{error}[/]")
            continue

        added_expr = ensure_tokens_in_pool(runner, positive + negative)

        extra_raw, verbose_active, exited = prompt_with_commands(
            console,
            "[bold cyan]Extra candidate words to include (optional)[/]",
            verbose_active,
            allow_empty=True,
            default="",
        )
        if exited:
            break
        extra_tokens = parse_word_list(extra_raw)

        added_extra = ensure_tokens_in_pool(runner, extra_tokens)

        if added_expr or added_extra:
            console.print(
                (
                    "[cyan]Candidate pool now contains "
                    f"{len(runner.candidate_pool)} words.[/]"
                )
            )

        try:
            results = runner.run(positive, negative, top_k=top_k)
        except ValueError as error:
            console.print(f"[red]{error}[/]")
            continue

        if verbose_active:
            render_verbose_steps(console, runner, positive, negative, results)

        render_results(console, positive, negative, results)


def parse_expression(raw: str | None) -> tuple[list[str], list[str]]:
    if not raw or not raw.strip():
        raise ValueError("Enter an expression like 'king - man + woman'.")

    tokens = raw.replace("+", " + ").replace("-", " - ").split()
    if not tokens:
        raise ValueError("Expression did not contain any words.")

    positives: list[str] = []
    negatives: list[str] = []
    sign = "+"
    for token in tokens:
        if token in {"+", "-"}:
            sign = token
            continue
        word = token.strip().lower()
        if not word:
            continue
        if sign == "-":
            negatives.append(word)
        else:
            positives.append(word)

    if not positives:
        raise ValueError("Provide at least one positive word (expression must start with a word).")
    return positives, negatives


def prompt_with_commands(
    console: Console,
    message: str,
    verbose_active: bool,
    *,
    allow_empty: bool,
    default: str | None = None,
) -> tuple[str, bool, bool]:
    while True:
        if default is None:
            raw = Prompt.ask(message)
        else:
            raw = Prompt.ask(message, default=default)

        if should_exit(raw):
            return "", verbose_active, True

        stripped = raw.strip() if raw else ""
        if stripped.startswith("/"):
            command = stripped.lower()
            if command == "/verbose":
                verbose_active = not verbose_active
                state = "enabled" if verbose_active else "disabled"
                console.print(f"[magenta]Verbose mode {state}.[/]")
                continue
            console.print(f"[yellow]Unknown command: {command}[/]")
            continue

        if stripped or allow_empty:
            return stripped, verbose_active, False

        console.print("[red]Please provide at least one word or type quit to exit.[/]")


def ensure_tokens_in_pool(runner: AnalogyRunner, tokens: Sequence[str]) -> bool:
    normalized = [word.lower() for word in tokens if word]
    missing = [word for word in normalized if word not in runner.candidate_pool]
    if missing:
        extended_pool = list(runner.candidate_pool) + missing
        runner.refresh_candidates(extended_pool)
        return True
    return False


def parse_word_list(raw: str | None) -> list[str]:
    if not raw:
        return []
    separators = [",", "\n", "\t"]
    normalized = raw
    for sep in separators:
        normalized = normalized.replace(sep, " ")
    return [token.strip().lower() for token in normalized.split() if token.strip()]


def should_exit(raw: str | None) -> bool:
    return raw is not None and raw.strip().lower() in EXIT_WORDS


def load_default_candidates(limit: int) -> list[str]:
    sampled = top_n_list("en", limit * 2, wordlist="best")
    accepted: list[str] = []
    for word in sampled:
        if word.isalpha():
            accepted.append(word.lower())
        if len(accepted) >= limit:
            break
    return accepted or ["king", "queen", "man", "woman", "cat", "dog", "meow", "bark"]


def render_verbose_steps(
    console: Console,
    runner: AnalogyRunner,
    positive: Sequence[str],
    negative: Sequence[str],
    results: List[Tuple[str, float]],
) -> None:
    console.print(Panel.fit("Step 1 · Parsed tokens", style="bold blue"))
    token_table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold magenta")
    token_table.add_column("Role", style="bold yellow")
    token_table.add_column("Token", style="bold white")
    for token in positive:
        token_table.add_row("positive", token, style="green")
    for token in negative:
        token_table.add_row("negative", token, style="red")
    console.print(token_table)

    if not positive and not negative:
        return

    all_tokens = list(positive) + list(negative)
    vectors = runner.embedder.embed(all_tokens)
    pos_count = len(positive)
    pos_vectors = vectors[:pos_count]
    neg_vectors = vectors[pos_count:]

    console.print(Panel.fit("Step 2 · Token embeddings", style="bold blue"))
    vector_table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold magenta")
    vector_table.add_column("Token", style="bold white")
    vector_table.add_column("‖v‖₂", justify="right", style="cyan")
    vector_table.add_column("First dims", style="white")
    for idx, token in enumerate(all_tokens):
        vec = vectors[idx]
        norm = torch.linalg.norm(vec).item()
        preview = _format_dims(vec)
        color = "green" if idx < pos_count else "red"
        vector_table.add_row(token, f"{norm:.4f}", preview, style=color)
    console.print(vector_table)

    console.print(Panel.fit("Step 3 · Composed vector", style="bold blue"))
    if vectors.size(0) == 0:
        return

    pos_sum = pos_vectors.sum(dim=0) if pos_vectors.size(0) else torch.zeros_like(vectors[0])
    neg_sum = neg_vectors.sum(dim=0) if neg_vectors.size(0) else torch.zeros_like(pos_sum)
    composed = runner.compose_vector(positive, negative)

    summary = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold magenta")
    summary.add_column("Component", style="bold yellow")
    summary.add_column("‖v‖₂", justify="right", style="cyan")
    summary.add_column("First dims", style="white")
    summary.add_row("Σ positive", f"{torch.linalg.norm(pos_sum).item():.4f}", _format_dims(pos_sum), style="green")
    summary.add_row("Σ negative", f"{torch.linalg.norm(neg_sum).item():.4f}", _format_dims(neg_sum), style="red")
    summary.add_row(
        "Normalized target",
        f"{torch.linalg.norm(composed).item():.4f}",
        _format_dims(composed),
        style="bold blue",
    )
    console.print(summary)

    if results:
        console.print(Panel.fit("Step 4 · Top match embeddings", style="bold blue"))
        match_table = Table(
            box=box.SIMPLE_HEAVY, show_header=True, header_style="bold magenta"
        )
        match_table.add_column("Rank", justify="right", style="bold yellow")
        match_table.add_column("Token", style="bold white")
        match_table.add_column("‖v‖₂", justify="right", style="cyan")
        match_table.add_column("First dims", style="white")
        for rank, (token, score) in enumerate(results, start=1):
            try:
                vec = runner.candidate_vector(token)
            except KeyError:
                continue
            norm = torch.linalg.norm(vec).item()
            match_table.add_row(
                str(rank),
                f"{token} (cos={score:.4f})",
                f"{norm:.4f}",
                _format_dims(vec),
            )
        console.print(match_table)


def render_results(console: Console, positive: list[str], negative: list[str], results: list[tuple[str, float]]) -> None:
    positive_label = ", ".join(positive) if positive else "none"
    negative_label = ", ".join(negative) if negative else "none"
    console.print(
        Panel.fit(
            f"Positive: [bold green]{positive_label}[/]  "
            f"Negative: [bold red]{negative_label}[/]",
            style="blue",
        )
    )

    if not results:
        console.print("[yellow]No candidates available after exclusions.[/]")
        return

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("#", justify="right", style="bold yellow")
    table.add_column("Token", style="bold white")
    table.add_column("Cosine", justify="right", style="green")

    for index, (token, score) in enumerate(results, start=1):
        table.add_row(str(index), token, f"{score:.4f}")

    console.print(table)


def _format_dims(vector: torch.Tensor, limit: int = 4) -> str:
    values = vector.detach().cpu().tolist()[:limit]
    return " ".join(f"{value:+.3f}" for value in values)


def main(argv: Iterable[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    run_demo(
        model_name=args.model,
        top_k=args.top_k,
        verbose=args.verbose,
        candidate_source=args.candidates,
        default_size=args.default_size,
    )


if __name__ == "__main__":
    main()
