"""Terminal prototype for the Phase 4 prediction engine (``python -m src.prediction``).

Interactive loop over :class:`src.prediction.MarkovPredictor` with commands to
change the order, strategy, top-k and mode. Everything displayed comes from the
structured result; percentages are rounded for display only.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
import re

from src.prediction import (DEFAULT_MODEL_DIR, DEFAULT_ORDER, DEFAULT_STRATEGY, DEFAULT_TOP_K,
                            NEXT_WORD, STRATEGIES, WORD_COMPLETION, MarkovPredictor,
                            ModelIntegrityError, PredictionResult, check_int)


def format_result(result: PredictionResult) -> str:
    """Render a result for the terminal; percentages are rounded for display only."""
    used = "none" if result.used_order is None else str(result.used_order)
    context = "none" if result.context_used is None else " ".join(result.context_used) or "(empty)"
    head = (f"requested order {result.requested_order} | used order {used}"
            f"{' (backoff)' if result.backoff_applied else ''} | context: {context} | status: {result.status}")
    if result.normalized_prefix is not None:
        head += f" | prefix: {result.normalized_prefix}"
    if result.context_reset:
        head += " | sentence ended: context reset"
    lines = [head]
    if result.context_count is not None:
        lines.append(f"C(s) = {result.context_count:,}")
    lines += [f"  {s.rank:>2}. {s.word:<20} count {s.count:>7,}  {s.probability:7.2%}"
              for s in result.suggestions]
    if result.backoff_applied or (result.strategy == "backoff" and result.used_order is None):
        lines.append("trace: " + " -> ".join(
            f"{a.order}:{a.status}" + ("" if a.context is None else f"[{' '.join(a.context)}]")
            for a in result.attempts))
    return "\n".join(lines)


HELP = """Commands:
  :order N               context order (0..{max_order})
  :strategy strict|backoff
  :topk N                number of suggestions (>= 1)
  :mode next|word        next-word prediction or word completion
  :help                  show this help
  :quit                  exit (Ctrl-D and Ctrl-C also exit)
In word mode the last whitespace-separated fragment of the line is the prefix and
the rest is the context; a line ending in a space has no prefix (use :mode next)."""
COMPLETION_RE = re.compile(r"(.*?)(\S+)\Z", re.DOTALL)
MODES = {"next": NEXT_WORD, "word": WORD_COMPLETION}


def _apply_command(line: str, settings: dict, max_order: int) -> str:
    """Apply one ``:command`` to the settings and return the message to print."""
    name, _, value = line[1:].partition(" ")
    value = value.strip()
    try:
        if name == "order":
            settings["order"] = check_int("order", int(value), 0, max_order)
        elif name == "topk":
            settings["top_k"] = check_int("top_k", int(value), 1)
        elif name == "strategy":
            if value not in STRATEGIES:
                raise ValueError(f"strategy must be one of {STRATEGIES}")
            settings["strategy"] = value
        elif name == "mode":
            if value not in MODES:
                raise ValueError("mode must be 'next' or 'word'")
            settings["mode"] = value
        elif name == "help":
            return HELP.format(max_order=max_order)
        else:
            return f"Unknown command {line!r}; type :help"
    except ValueError as error:
        return f"Invalid value: {error}"
    return "settings: " + ", ".join(f"{k}={v}" for k, v in settings.items())


def _answer(predictor: MarkovPredictor, line: str, settings: dict) -> str:
    """Run one query line in the current mode and format the result."""
    options = dict(order=settings["order"], top_k=settings["top_k"], strategy=settings["strategy"])
    if settings["mode"] == "next":
        return format_result(predictor.predict_next(line, **options))
    match = COMPLETION_RE.match(line)
    if not match:
        return "No prefix: the line is empty or ends with a space. Type a word fragment, or use :mode next."
    return format_result(predictor.complete_word(match.group(1), match.group(2), **options))


def main(argv: Sequence[str] | None = None, input_fn: Callable[[str], str] = input,
         print_fn: Callable[..., None] = print) -> int:
    """Run the interactive terminal prototype; returns the exit code."""
    parser = argparse.ArgumentParser(prog="python -m src.prediction",
                                     description="Markov chain autocomplete (terminal prototype).")
    parser.add_argument("--order", type=int, help="context order (default: min(3, max trained order))")
    parser.add_argument("--strategy", choices=STRATEGIES, default=DEFAULT_STRATEGY)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--mode", choices=tuple(MODES), default="next")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--no-verify", action="store_true", help="skip artifact checksum verification")
    args = parser.parse_args(argv)
    try:
        predictor = MarkovPredictor.from_directory(args.model_dir, verify=not args.no_verify)
        order = min(DEFAULT_ORDER, predictor.max_order) if args.order is None else args.order
        predictor.validate(order, args.top_k, args.strategy)
    except (ModelIntegrityError, OSError, TypeError, ValueError) as error:
        print_fn(f"error: {error}")
        return 2
    settings = dict(order=order, top_k=args.top_k, strategy=args.strategy, mode=args.mode)
    print_fn(f"Loaded orders 0..{predictor.max_order}. Type text, or :help for commands.")
    while True:
        try:
            line = input_fn(f"[{settings['mode']}] > ")
        except (EOFError, KeyboardInterrupt):
            print_fn("")
            return 0
        if line.strip() == ":quit":
            return 0
        print_fn(_apply_command(line.strip(), settings, predictor.max_order)
                 if line.startswith(":") else _answer(predictor, line, settings))


if __name__ == "__main__":
    raise SystemExit(main())
