"""Command line entry point. Exit codes: 0 no red flags, 1 red flags, 2 error, 130 interrupted."""
import argparse
import ast
import datetime
import json
import math
import os
import signal
import sys
from pathlib import Path

# No heavy linear algebra here. One BLAS thread keeps the process single-threaded, so the
# sandbox can fork (milliseconds) however many cores there are. Set before numpy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from . import __version__, keyframes, llm  # noqa: E402
from .check import check  # noqa: E402
from .prompt import build_prompt, build_repair_prompt  # noqa: E402
from .report import format_report  # noqa: E402
from .sandbox import RewardError, extract_code  # noqa: E402


def _seconds(text):
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("must be a positive, finite number of seconds")
    return value


def _positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _seed(text):
    value = int(text)
    if not 0 <= value < 2 ** 31:
        raise argparse.ArgumentTypeError("must be between 0 and 2**31 - 1")
    return value


def _rounds(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _image(text):
    if Path(text).suffix.lower() not in (".png", ".jpg", ".jpeg"):
        raise argparse.ArgumentTypeError("the file name must end in .png or .jpg")
    return text


def build_parser():
    parser = argparse.ArgumentParser(prog="reward-check", description="Check a reward function "
                                     "on hand-posed Go1 keyframes, then train and replay it in MuJoCo.")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help, model=True):
        p = commands.add_parser(name, help=help)
        which = p.add_mutually_exclusive_group(required=True)
        which.add_argument("--stage", choices=keyframes.STAGES, help="a built-in stage")
        which.add_argument("--keyframes", metavar="FILE", help="your own keyframe YAML")
        if model:
            p.add_argument("--model-dir", help="folder containing the Menagerie go1.xml")
        return p

    score = command("score", "score an existing reward file")
    score.add_argument("file")
    run = command("run", "ask an LLM for a reward, then score it")
    run.add_argument("description", nargs="?", help="what you want (default: stage description)")
    server = run.add_mutually_exclusive_group(required=True)
    server.add_argument("--ollama", metavar="MODEL", help="Ollama model name")
    server.add_argument("--openai-url", help="OpenAI-compatible server (also give --model)")
    run.add_argument("--model", help="model name for --openai-url")
    run.add_argument("--ollama-url", default=llm.OLLAMA_URL)
    run.add_argument("--temperature", type=float, help="sampling temperature (default: the server's)")
    run.add_argument("--rounds", type=_rounds, default=1,
                     help="send the flags back and ask for a fix, up to this many attempts")
    for p in (score, run):
        p.add_argument("--json", metavar="FILE", help="also write the full report as JSON")
        p.add_argument("--render", metavar="IMAGE", type=_image,
                       help="also draw the poses with their scores (.png or .jpg)")
        p.add_argument("--no-color", action="store_true")
        p.add_argument("--timeout", type=_seconds, default=5.0, help="seconds for the reward code")
    command("prompt", "print the LLM prompt", model=False).add_argument("description", nargs="?")
    command("poses", "list a stage's keyframes").add_argument("--render", metavar="IMAGE",
                                                             type=_image)
    commands.add_parser("fetch-model", help="download the Go1 model from MuJoCo Menagerie")
    tr = commands.add_parser("train", help="train the Go1 in MuJoCo with PPO on a reward (built-in stages)")
    tr.add_argument("--stage", choices=keyframes.STAGES, required=True)
    tr.add_argument("file", help="the reward file or saved LLM reply")
    tr.add_argument("--out", required=True, help="folder for the policy and its training log")
    tr.add_argument("--steps", type=_positive, default=3_000_000,
                    help="steps to train (with --resume: additional steps on top of the saved run)")
    tr.add_argument("--envs", type=_positive, default=8,
                    help="parallel simulations (default 8: fastest on 2 cores in our tests)")
    tr.add_argument("--seed", type=_seed, default=0)
    tr.add_argument("--end-on-leg-contact", action="store_true",
                    help="end an episode when a thigh, shin or hip touches the floor (not only the trunk)")
    tr.add_argument("--init-from", metavar="FOLDER",
                    help="start from another training run's network (e.g. walk from hold)")
    again = tr.add_mutually_exclusive_group()
    again.add_argument("--resume", action="store_true", help="continue the run in --out")
    again.add_argument("--overwrite", action="store_true", help="replace the run in --out")
    tr.add_argument("--allow-failing", action="store_true",
                    help="train even if the reward fails the check (recorded in check.json)")
    tr.add_argument("--model-dir", help="folder containing the Menagerie go1.xml")
    pl = commands.add_parser("play", help="replay a trained policy: measurements, optional video. "
                             "Only replay folders you trust: their reward.py runs in this process.")
    pl.add_argument("out", help="the --out folder of `train`, or one in trained/")
    pl.add_argument("--stage", choices=keyframes.STAGES, help="checked against the run (default: the run's)")
    pl.add_argument("--video", metavar="MP4")
    pl.add_argument("--episodes", type=_positive, default=5)
    pl.add_argument("--seed", type=_seed, default=100, help="seed of the first episode")
    pl.add_argument("--json", metavar="FILE", help="also write the measurements as JSON")
    pl.add_argument("--zero-actions", action="store_true",
                    help="baseline: hold every joint at the start pose instead of running the policy")
    pl.add_argument("--model-dir", help="folder containing the Menagerie go1.xml")
    return parser


def _reward_source(path):
    text = Path(path).read_text(encoding="utf-8")
    try:
        ast.parse(text)
        return text  # a plain Python file
    except (SyntaxError, ValueError, RecursionError):
        return extract_code(text)  # a whole LLM reply


def _train(args):
    try:
        return _train_command(args)
    except KeyboardInterrupt as stop:
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # a repeat press must not interrupt the shutdown
        if getattr(stop, "saved_steps", None):
            print(f"interrupted: progress saved in {args.out} at {stop.saved_steps:,} steps "
                  "(continue with --resume)", file=sys.stderr)
        elif not hasattr(stop, "saved_steps") and (Path(args.out) / "run.json").exists():
            # interrupted outside the save handler: say what is on disk rather than guess
            steps = json.loads((Path(args.out) / "run.json").read_text()).get("steps", 0)
            print(f"interrupted: {args.out} holds a run saved at {steps:,} steps (continue with --resume)",
                  file=sys.stderr)
        else:
            print("interrupted: nothing was saved", file=sys.stderr)
        return 130


class _SigintDeferred:
    """Hold Ctrl-C until the block ends, then raise it. A KeyboardInterrupt in the middle of
    importing an extension module (mujoco, torch) can leave a half-initialised module behind and
    surface as ImportError: 'initialization failed'."""

    def __enter__(self):
        self.hit = False
        try:
            self.old = signal.signal(signal.SIGINT, self._note)
        except ValueError:      # not the main thread: nothing to defer
            self.old = None
        return self

    def _note(self, *_):
        self.hit = True

    def __exit__(self, kind, *_):
        if self.old is not None:
            signal.signal(signal.SIGINT, self.old)
        if self.hit and kind is None:
            raise KeyboardInterrupt
        return False


def _train_command(args):
    try:
        with _SigintDeferred():
            import mujoco  # noqa: F401
            import torch  # noqa: F401
            import stable_baselines3  # noqa: F401
            from . import train
    except ImportError as e:
        raise RewardError(f"{e.name} is missing: {train_hint()}") from None
    code = _reward_source(args.file)
    stage, _ = keyframes.load(args.stage, args.model_dir)
    report = check(code, stage)
    errors = [f for f in report["flags"] if f["kind"] == "error"]
    if errors:
        print("This reward does not run on the poses: " + errors[0]["message"], file=sys.stderr)
        return 1
    if not report["passed"]:
        if not args.allow_failing:
            print("This reward fails the check, so training would optimise the wrong thing:", file=sys.stderr)
            for f in report["flags"]:
                if f["level"] == "red":
                    print("  " + f["message"], file=sys.stderr)
            print("Fix it, or pass --allow-failing to train anyway.", file=sys.stderr)
            return 1
        print("warning: training a reward that fails the check (--allow-failing)", file=sys.stderr)
    train.train(code, args.stage, args.out, args.steps, n_envs=args.envs, model_dir=args.model_dir,
                seed=args.seed, resume=args.resume, overwrite=args.overwrite, check_report=report,
                end_on_leg_contact=args.end_on_leg_contact, init_from=args.init_from)
    print(f"policy saved in {args.out}")
    return 0


def train_hint():
    return ("training needs PyTorch and the [train] extra: pip install torch --index-url "
            "https://download.pytorch.org/whl/cpu, then pip install -e '.[train]'")


def _play(args):
    from .render import prepare_gl
    prepare_gl(render=bool(args.video))
    try:
        with _SigintDeferred():
            import mujoco  # noqa: F401
            import torch  # noqa: F401
            import gymnasium  # noqa: F401
            from . import train
    except ImportError as e:
        raise RewardError(f"{e.name} is missing: {train_hint()}") from None
    stage, results, _ = train.play(args.out, args.stage, video=args.video, episodes=args.episodes,
                                   model_dir=args.model_dir, seed=args.seed, zero=args.zero_actions)
    print(f"stage: {stage}" + (" (zero actions: baseline, not the policy)" if args.zero_actions else ""))
    for i, r in enumerate(results, 1):
        print(f"episode {i}: " + json.dumps(r, allow_nan=False))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1, allow_nan=False))
    return 0


def _render(model, stage, report, path):
    from .render import RenderUnavailable, render_grid
    try:
        render_grid(model, stage, report, path)
        print(f"rendered {path}")
    except RenderUnavailable as e:
        print(f"rendering skipped, not available here: {e}", file=sys.stderr)


def _show(args, stage, model, report):
    print(format_report(report, colour=sys.stdout.isatty() and not args.no_color))
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.render:
        _render(model, stage, report, args.render)
    return 0 if report["passed"] else 1


def _run(args, stage, model):
    """Ask the LLM; with --rounds, send the flags back until the reward passes."""
    if args.openai_url and not args.model:
        raise llm.LLMError("--openai-url also needs --model")
    task = build_prompt(stage.description, args.description or stage.description)
    folder = Path("runs") / f"{datetime.datetime.now():%Y%m%d-%H%M%S-%f}-{stage.name}"
    folder.mkdir(parents=True)
    (folder / "settings.json").write_text(json.dumps(
        {"server": "ollama" if args.ollama else "openai", "model": args.ollama or args.model,
         "url": args.ollama_url if args.ollama else args.openai_url, "temperature": args.temperature,
         "rounds": args.rounds, "stage": stage.name, "reward_check": __version__}, indent=1))
    prompt = task
    for attempt in range(1, args.rounds + 1):
        saved = folder / f"attempt-{attempt}"
        saved.mkdir(parents=True)
        (saved / "prompt.txt").write_text(prompt, encoding="utf-8")
        reply = (llm.ollama_generate(prompt, args.ollama, args.ollama_url, args.temperature) if args.ollama
                 else llm.openai_generate(prompt, args.model, args.openai_url, args.temperature))
        (saved / "reply.txt").write_text(reply, encoding="utf-8")
        report, code, error = None, reply, None
        try:
            code = extract_code(reply)
            (saved / "reward.py").write_text(code, encoding="utf-8")
            report = check(code, stage, args.timeout)
            (saved / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
            flags = "\n".join(f["message"] for f in report["flags"])
        except RewardError as e:
            error = e
            flags = f"ERROR: {e}"
        (saved / "flags.txt").write_text(flags + "\n", encoding="utf-8")
        if report and report["passed"]:
            break
        if attempt < args.rounds:
            print(f"round {attempt}: red flags, asking for a fix")
            prompt = build_repair_prompt(task, code, flags)
    print(f"saved each attempt in {folder}\n")
    if report is None:
        raise RewardError(f"round {attempt}: {error}")
    status = _show(args, stage, model, report)
    if args.rounds > 1:
        print(f"\nclean after {attempt} round(s)" if report["passed"] else
              f"\nstill has red flags after {attempt} round(s)")
    return status


def dispatch(args):
    if args.command == "train":
        return _train(args)
    if args.command == "play":
        return _play(args)
    if args.command == "fetch-model":
        from .model import fetch_model
        print(f"model ready in {fetch_model()}")
        return 0
    source = args.stage or Path(args.keyframes)
    if args.command == "prompt":
        spec, _ = keyframes.read_spec(source)
        print(build_prompt(spec["description"], args.description or spec["description"]))
        return 0
    stage, model = keyframes.load(source, args.model_dir, render=bool(args.render))
    if args.command == "poses":
        print(f"{stage.name}: {stage.description}\n")
        for p in stage.poses:
            print(f"{p.name} ({p.role}): {p.description}")
            print(f"    pitch {math.degrees(p.state.trunk_pitch):.0f} deg, head "
                  f"{p.state.head_height:.2f} m, feet down: "
                  f"{' '.join(k for k, v in p.state.foot_contact.items() if v) or 'none'}")
            for problem in p.problems:
                print(f"    PROBLEM: {problem}")
        if args.render:
            _render(model, stage, None, args.render)
        return 0
    if args.command == "run":
        return _run(args, stage, model)
    code = _reward_source(args.file)
    return _show(args, stage, model, check(code, stage, args.timeout))


def entry():
    """Console script and `python -m`: exit 130 after Ctrl-C. On Python 3.11 a KeyboardInterrupt
    that passed through an import can make the interpreter re-raise SIGINT at exit (code -2),
    so leave directly once the output is flushed."""
    rc = main()
    if rc == 130:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except (OSError, ValueError):
                pass
        os._exit(130)
    return rc


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return dispatch(args)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except Exception as e:
        import subprocess
        expected = (RewardError, llm.LLMError, OSError, ValueError, subprocess.CalledProcessError)
        if not isinstance(e, expected):
            raise
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
