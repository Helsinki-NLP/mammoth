"""mammoth_serve: run a local Mammoth translation server.

    mammoth_serve --model path/to/checkpoint_dir                 # training checkpoint
    mammoth_serve --model ./model                                # folder made by mammoth_download
    mammoth_serve --model org/mammoth-modular --tasks eng-spa,deu-fra
    mammoth_serve --model path/to/checkpoint_dir --tasks eng-spa --src in.txt.gz --output out.txt

--model takes a training checkpoint directory or any HF export (modular, --single-artifact
bundle, standalone; local directory or Hub repo id). By default only directions whose files
are already on disk are loaded, so a folder made by mammoth_download serves what was
downloaded into it, and nothing is downloaded at start. Other directions can be loaded
(and, if needed, downloaded) later from the web page or with POST /api/tasks.
API: see mammoth/serving/app.py.

With --src the server does not start: the file is translated with the one direction in
--tasks and the command exits. The input is read like training data: plain text has one
segment per line, with line breaks and tabs inside a segment written as \\n and \\t
(and a backslash as \\\\); a .jsonl(.gz) file has one {"text": ...} record per segment.
The output has exactly one translation per input segment, in order (empty lines stay
empty): plain text escaped the same way, or JSONL records with --jsonl.
"""

import argparse
import gzip
import logging
import sys
from itertools import islice

import torch

from mammoth.inputters.corpus_io import format_output_line, open_corpus_lines, unescape_text
from mammoth.serving import ComponentPool, GenerationSettings, TranslationEngine, open_source

logger = logging.getLogger("mammoth_serve")

CHUNK_LINES = 10000  # file mode: lines read and translated at a time

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def get_parser() -> argparse.ArgumentParser:
    defaults = GenerationSettings()
    p = argparse.ArgumentParser(prog="mammoth_serve", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True,
                   help="Training checkpoint directory, or HF export: local directory or Hub repo id")
    p.add_argument("--tasks", default="downloaded",
                   help="Directions to load at start: comma-separated 'src-tgt' list, "
                        "'downloaded' (default: the trained tasks, plus the directions downloaded "
                        "with mammoth_download, whose files are on disk), 'trained' (every trained "
                        "task), 'all' (also every zero-shot direction) or 'none'")
    p.add_argument("--step", type=int, default=None,
                   help="Checkpoint step to load (training checkpoints; default: best, else latest)")
    p.add_argument("--device", default="auto", help="cpu, cuda, cuda:N or mps; auto = cuda if available, else cpu")
    p.add_argument("--dtype", choices=sorted(DTYPES), default="fp32",
                   help="Weight dtype (default fp32; bf16 halves memory)")
    p.add_argument("--threads", type=int, default=None, help="CPU threads for torch (default: torch's choice)")
    p.add_argument("--host", default="127.0.0.1",
                   help="Interface to listen on (default: this machine only; 0.0.0.0 for all)")
    p.add_argument("--port", type=int, default=8888)
    f = p.add_argument_group("file mode (translate a file and exit instead of starting the server)")
    f.add_argument("--src", default=None,
                   help="Input file, one segment per line; .gz is read as gzip, '-' is stdin. "
                        "Needs exactly one direction in --tasks")
    f.add_argument("--output", default="-",
                   help="Output file, one translation per line (line breaks inside escaped as \\n); "
                        ".gz is written as gzip (default: stdout)")
    f.add_argument("--jsonl", action="store_true",
                   help='Write each translation as a JSONL record {"text": ...}, keeping its line breaks')
    g = p.add_argument_group("generation defaults (requests may lower max_new_tokens or change num_beams)")
    g.add_argument("--num-beams", type=int, default=defaults.num_beams)
    g.add_argument("--max-new-tokens", type=int, default=defaults.max_new_tokens)
    g.add_argument("--max-length-factor", type=float, default=defaults.max_length_factor)
    g.add_argument("--max-batch-size", type=int, default=defaults.max_batch_size)
    g.add_argument("--max-batch-tokens", type=int, default=defaults.max_batch_tokens)
    return p


def startup_tasks(spec: str, available: dict, downloaded: set = frozenset(),
                  requested: tuple = ()) -> list[str]:
    """The directions named by --tasks, checked against what the model can serve.

    downloaded: directions whose files are on disk; requested: directions the user
    downloaded with mammoth_download (they may be zero-shot).
    """
    if spec == "none":
        return []
    if spec == "downloaded":
        return sorted(t for t, info in available.items()
                      if (info["trained"] or t in requested) and t in downloaded)
    if spec == "trained":
        return sorted(t for t, info in available.items() if info["trained"])
    if spec == "all":
        return sorted(available)
    tasks = [t.strip() for t in spec.split(",") if t.strip()]
    unknown = [t for t in tasks if t not in available]
    if unknown:
        raise ValueError(f"Cannot serve {unknown}; this model serves: {', '.join(sorted(available))}")
    return tasks


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def open_text(path: str, mode: str):
    """A text file handle; '-' is stdin/stdout and a .gz path is (de)compressed."""
    if path == "-":
        return open((sys.stdin if mode == "r" else sys.stdout).fileno(), mode, encoding="utf-8", closefd=False)
    opener = gzip.open if path.endswith(".gz") else open
    return opener(path, mode + "t", encoding="utf-8")


def read_segments(src: str):
    """Segments of src as the training reader gives them (see corpus_io.open_corpus_lines);
    '-' is stdin, read as plain text."""
    if src != "-":
        yield from open_corpus_lines(src)
        return
    with open_text(src, "r") as fin:
        for line in fin:
            yield unescape_text(line.rstrip("\r\n"))


def translate_file(engine: TranslationEngine, task: str, src: str, output: str, jsonl: bool = False) -> int:
    """Translate src segment by segment into output; returns the number of segments.

    Read in chunks, so a large file neither has to fit in memory nor shows no progress for
    hours; within a chunk the engine sorts segments by length for batching.
    """
    n = 0
    segments = read_segments(src)
    with open_text(output, "w") as fout:
        while chunk := list(islice(segments, CHUNK_LINES)):
            for hyp in engine.translate(task, chunk):
                fout.write(format_output_line(hyp, jsonl))
            fout.flush()
            n += len(chunk)
            logger.info("Translated %d lines", n)
    return n


def build_engine(args) -> TranslationEngine:
    if args.threads:
        torch.set_num_threads(args.threads)
    settings = GenerationSettings(
        num_beams=args.num_beams, max_new_tokens=args.max_new_tokens, max_length_factor=args.max_length_factor,
        max_batch_size=args.max_batch_size, max_batch_tokens=args.max_batch_tokens)
    source = open_source(args.model, step=args.step)
    pool = ComponentPool(source, device=resolve_device(args.device), dtype=DTYPES[args.dtype])
    engine = TranslationEngine(pool, settings)
    tasks = startup_tasks(args.tasks, pool.available_tasks(), pool.downloaded_tasks(),
                          source.downloaded_directions)
    if not tasks:
        logger.info("No direction to load at start: pick one on the web page, or pass --tasks")
    for task in tasks:
        logger.info("Loading %s", task)
        pool.add_task(task)
    # Shared components are the same parameter objects in every task: count each once.
    params = {id(p): p.numel() for t in pool.loaded_tasks().values() for p in t.model.parameters()}
    logger.info("Loaded %d direction(s): %d component(s), %.1fM parameters, on %s (%s); "
                "%d directions available", len(tasks), len(pool.loaded_components()),
                sum(params.values()) / 1e6, pool.device, args.dtype, len(pool.available_tasks()))
    return engine


def main(argv=None):
    parser = get_parser()
    args = parser.parse_args(argv)
    # stderr, so that file mode can write translations to stdout.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stderr)
    if args.src is not None:
        if args.tasks in ("downloaded", "trained", "all", "none") or "," in args.tasks:
            parser.error("--src needs exactly one direction in --tasks, e.g. --tasks eng-spa")
        try:
            engine = build_engine(args)
        except (ValueError, FileNotFoundError) as e:
            parser.error(str(e))
        translate_file(engine, args.tasks.strip(), args.src, args.output, jsonl=args.jsonl)
        return
    try:
        import uvicorn
        from mammoth.serving.app import create_app
    except ImportError:
        parser.error("mammoth_serve needs the server extras: pip install 'mammoth-nlp[server]'")
    try:
        engine = build_engine(args)
    except (ValueError, FileNotFoundError) as e:
        parser.error(str(e))
    uvicorn.run(create_app(engine), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
