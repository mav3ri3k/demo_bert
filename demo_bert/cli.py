"""Interactive bag-of-words analogy demo with colorful Rich output."""

from __future__ import annotations

import argparse
from typing import Iterable, Sequence

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from wordfreq import top_n_list

from .analogy import AnalogyRunner
from .embedder import BertEmbedder

EXIT_WORDS = {"quit", "exit", "q"}
DEFAULT_CANDIDATE_LIMIT = 5000


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Interactive BERT bag-of-words analogy explorer.")
    parser.add_argument(
        "--model",
        default="prajjwal1/bert-tiny",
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
        "Words are treated as an unordered bag."
    )

    if verbose:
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
        expression = Prompt.ask("[bold cyan]Enter analogy expression (e.g. king - man + animal)[/]")
        if should_exit(expression):
            break
        try:
            positive, negative = parse_expression(expression)
        except ValueError as error:
            console.print(f"[red]{error}[/]")
            continue

        extra_candidates = Prompt.ask(
            "[bold cyan]Extra candidate words to include (optional)[/]",
            default="",
        )
        if should_exit(extra_candidates):
            break
        extra_tokens = parse_word_list(extra_candidates)

        ensure_tokens_in_pool(runner, positive + negative + extra_tokens)

        if extra_tokens:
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


def ensure_tokens_in_pool(runner: AnalogyRunner, tokens: Sequence[str]) -> None:
    normalized = [word.lower() for word in tokens if word]
    missing = [word for word in normalized if word not in runner.candidate_pool]
    if missing:
        extended_pool = list(runner.candidate_pool) + missing
        runner.refresh_candidates(extended_pool)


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
