"""Command-line interface: `ragbot ingest`, `ragbot ask`, `ragbot search`, `ragbot chat`."""

from __future__ import annotations

import json
import logging

import typer

from .service import RAGService

app = typer.Typer(add_completion=False, help="Grounded RAG chatbot over a knowledge base.")


def _print_answer(result: dict) -> None:
    typer.secho(result["answer"], bold=True)
    for c in result["citations"]:
        loc = c["source"] + (f" p.{c['page']}" if c.get("page") else "") + (f" § {c['section']}" if c.get("section") else "")
        typer.secho(f"  [{c['ref']}] {loc}", fg="cyan")
    typer.secho(f"  trace={' → '.join(result['trace'])}  latency={result['latency_ms']}", dim=True)


@app.command()
def ingest(
    path: str = typer.Argument("data/kb", help="File or directory to ingest"),
    force: bool = typer.Option(False, help="Re-embed even unchanged files"),
):
    """Ingest a file or directory into the vector index."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    report = RAGService().ingest(path, force=force)
    typer.echo(json.dumps(report.__dict__, indent=2))


@app.command()
def ask(question: str):
    """Ask a single question."""
    svc = RAGService()
    if not len(svc.store):
        typer.secho("Knowledge base is empty — run `ragbot ingest` first.", fg="red", err=True)
        raise typer.Exit(1)
    _print_answer(svc.ask(question))


@app.command()
def search(query: str, k: int = 5):
    """Show raw retrieval results (no LLM)."""
    for h in RAGService().search(query, k):
        typer.secho(f"{h.score:.4f}  {h.chunk.metadata.get('source')}  § {h.chunk.metadata.get('section')}", fg="cyan")
        typer.echo("    " + h.chunk.text[:200].replace("\n", " ") + "…")


@app.command()
def chat():
    """Interactive chat loop."""
    svc = RAGService()
    typer.echo(f"Loaded {len(svc.store)} chunks. Ctrl-D to exit.")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q:
            _print_answer(svc.ask(q))


if __name__ == "__main__":
    app()
