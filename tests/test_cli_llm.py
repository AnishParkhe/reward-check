import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from reward_check import llm
from reward_check.cli import main
from reward_check.render import RenderUnavailable, borders, render_grid

ROOT = Path(__file__).resolve().parents[1]
STATIC = str(Path(__file__).parent / "fixtures" / "walk_static.yaml")


def python(*args, **kwargs):
    return subprocess.run([sys.executable, *args], capture_output=True, text=True, cwd=ROOT,
                          **kwargs)


@pytest.fixture
def server(examples):
    """A stand-in for Ollama and an OpenAI-compatible server on localhost.

    Answers with the queued rewards in turn, then keeps giving the good one.
    """
    queue, seen = [], []

    def reply():
        name = queue.pop(0) if queue else "walk_reward_good"
        return "I can't." if name is None else f"Sure.\n```python\n{examples(name)}```\n"

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, dict(self.headers), body))
            known = self.path in ("/api/generate", "/v1/chat/completions")
            answer = {}
            if known:
                text = reply()
                answer = ({"response": text} if self.path == "/api/generate"
                          else {"choices": [{"message": {"content": text}}]})
            self.send_response(200 if known else 404)
            self.end_headers()
            self.wfile.write(json.dumps(answer).encode())

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", seen, queue
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def no_proxy(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


def ollama(url, *extra):
    return ["run", "--stage", "walk", "--ollama", "some-model", "--ollama-url", url, *extra]


def test_run_with_ollama(server, tmp_path, monkeypatch, capsys):
    url, seen, _ = server
    monkeypatch.chdir(tmp_path)
    assert main(ollama(url, "back legs up")) == 0
    path, _, body = seen[0]
    assert path == "/api/generate" and body["stream"] is False and body["model"] == "some-model"
    assert "back legs up" in body["prompt"]
    saved = next((tmp_path / "runs").iterdir()) / "attempt-1"
    assert "```python" in (saved / "reply.txt").read_text()
    assert (saved / "reward.py").read_text().startswith("# Hand-written")
    assert "No red flags" in capsys.readouterr().out


def test_url_without_scheme(server, tmp_path, monkeypatch):
    url, _, _ = server
    monkeypatch.chdir(tmp_path)
    bare = url.removeprefix("http://")
    assert main(ollama(bare)) == 0
    assert main(["run", "--stage", "walk", "--openai-url", bare, "--model", "m"]) == 0


def test_run_with_openai_compatible(server, tmp_path, monkeypatch):
    url, seen, _ = server
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    assert main(["run", "--stage", "walk", "--openai-url", url + "/v1", "--model", "m"]) == 0
    path, headers, body = seen[0]
    assert path == "/v1/chat/completions" and headers["Authorization"] == "Bearer test-key"
    assert body["messages"][0]["role"] == "user"


def test_rounds_send_the_flags_back_until_clean(server, tmp_path, monkeypatch, capsys):
    url, seen, queue = server
    monkeypatch.chdir(tmp_path)
    queue.append("walk_reward_swapped_legs")
    assert main(ollama(url, "--rounds", "5")) == 0
    assert len(seen) == 2
    repair = seen[1][2]["prompt"]
    assert "front and back legs are swapped" in repair and "BUG" not in seen[0][2]["prompt"]
    assert 'front = ("RR", "RL")' in repair and "WRONG ORDER" in repair
    run = next((tmp_path / "runs").iterdir())
    assert sorted(p.name for p in run.iterdir()) == ["attempt-1", "attempt-2", "settings.json"]
    settings = json.loads((run / "settings.json").read_text())
    assert settings["server"] == "ollama" and settings["rounds"] == 5 and settings["temperature"] is None
    assert "WRONG ORDER" in (run / "attempt-1" / "flags.txt").read_text()
    assert "clean after 2 round(s)" in capsys.readouterr().out


def test_rounds_give_up(server, tmp_path, monkeypatch, capsys):
    url, seen, queue = server
    monkeypatch.chdir(tmp_path)
    queue.extend([None, "walk_reward_pitch_sign"])  # first a reply without code
    assert main(ollama(url, "--rounds", "2")) == 1
    assert "no code block with def reward found" in seen[1][2]["prompt"]
    assert "still has red flags after 2 round(s)" in capsys.readouterr().out
    queue.append(None)
    assert main(ollama(url)) == 2


def test_rounds_send_back_the_state_field_message(server, tmp_path, monkeypatch, examples):
    url, seen, queue = server
    monkeypatch.chdir(tmp_path)
    queue.append(None)
    replies = iter(["```python\ndef reward(s):\n    return {'a': s.pitch}\n```",
                    f"```python\n{examples('walk_reward_good')}```"])
    monkeypatch.setattr(llm, "ollama_generate", lambda prompt, *a: seen.append(prompt) or next(replies))
    assert main(ollama(url, "--rounds", "2")) == 0
    assert "line 2: s.pitch is not a state field; fields are: trunk_pitch" in seen[1]


def test_projection_centres_the_lookat_point(model):
    import types

    import numpy as np

    from reward_check.render import HEIGHT, WIDTH, project

    camera = types.SimpleNamespace(azimuth=55, elevation=-28, distance=1.75,
                                   lookat=np.array([0.0, 0.0, 0.43]))
    assert project(model, camera, camera.lookat) == pytest.approx((WIDTH / 2, HEIGHT / 2))
    assert project(model, camera, camera.lookat + [0, 0, 0.3])[1] < HEIGHT / 2


def test_llm_errors(server):
    url, _, _ = server
    with pytest.raises(llm.LLMError, match="HTTP 404"):
        llm.ollama_generate("p", "m", url + "/nowhere")
    with pytest.raises(llm.LLMError):
        llm.ollama_generate("p", "m", "http://127.0.0.1:1")


def test_exit_codes_and_json(example_path, tmp_path, capsys):
    out = tmp_path / "report.json"
    assert main(["score", "--stage", "walk", example_path("walk_reward_good")]) == 0
    assert main(["score", "--stage", "walk", example_path("walk_reward_pitch_sign"),
                 "--json", str(out)]) == 1
    assert json.loads(out.read_text())["passed"] is False
    assert main(["score", "--stage", "walk", str(tmp_path / "missing.py")]) == 2
    evil = tmp_path / "evil.py"
    evil.write_text("import os\n")
    assert main(["score", "--stage", "walk", str(evil)]) == 2
    assert main(["poses", "--stage", "hold", "--model-dir", str(tmp_path)]) == 2
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize("xml", [
    "<mujoco><worldbody>",  # malformed
    "<mujoco/>",  # someone else's model
    '<mujoco><worldbody><body name="trunk"><freejoint/><geom size="0.1"/></body></worldbody>'
    "</mujoco>",
    None,  # the real one with the home keyframe removed
])
def test_wrong_model_is_a_clean_error(xml, tmp_path, capsys):
    real = Path(os.environ.get("REWARD_CHECK_GO1")
                or Path.home() / ".cache" / "reward-check" / "unitree_go1")
    if xml is None:
        xml = (real / "go1.xml").read_text().split("<keyframe>")[0] + "</mujoco>"
        (tmp_path / "assets").symlink_to(real / "assets")
    (tmp_path / "go1.xml").write_text(xml)
    assert main(["poses", "--stage", "walk", "--model-dir", str(tmp_path)]) == 2
    assert "is not the Menagerie Go1 model" in capsys.readouterr().err


@pytest.mark.parametrize("args", [
    ["--timeout", "0"], ["--timeout", "-1"], ["--timeout", "nan"], ["--timeout", "inf"],
    ["--render", "grid.gif"], ["--render", "grid"],
])
def test_bad_options_are_refused_before_scoring(args, example_path, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["score", "--stage", "walk", example_path("walk_reward_good"), *args])
    assert stop.value.code == 2
    assert capsys.readouterr().out == ""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_ctrl_c_exits_130_without_a_traceback(tmp_path):
    slow = tmp_path / "slow.py"
    slow.write_text("def reward(s):\n    for i in range(10**12):\n        pass\n")
    process = subprocess.Popen(
        [sys.executable, "-m", "reward_check", "score", "--stage", "walk", str(slow),
         "--timeout", "60"], cwd=ROOT, stderr=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        start_new_session=True)
    time.sleep(2.0)
    os.killpg(process.pid, signal.SIGINT)  # what a terminal does
    _, error = process.communicate(timeout=20)
    assert process.returncode == 130 and "Traceback" not in error, error


def test_custom_keyframes(example_path, tmp_path, capsys):
    assert main(["poses", "--keyframes", STATIC]) == 0
    assert "handstand_step_left" in capsys.readouterr().out
    assert main(["score", "--keyframes", STATIC, example_path("walk_reward_good")]) == 0
    assert main(["score", "--keyframes", STATIC, example_path("walk_reward_swapped_legs")]) == 1
    assert main(["prompt", "--keyframes", STATIC]) == 0
    assert "Walk forward on the front legs" in capsys.readouterr().out


@pytest.mark.parametrize("old, new, message", [
    ("stage: walk", "stage: ../walk", "`stage` must be a name"),
    ("role: good", "role: great", "`role` must be good or bad"),
    ("pitch_deg: 70", "pitch: 70", "unknown keys: pitch"),
    ("pitch_deg: 70", "pitch_deg: .nan", "must be a finite number"),
    pytest.param("pitch_deg: 70", "pitch_deg: 1" + "0" * 400, "must be a finite number",
                 id="huge-integer"),
    ("FR: [0, 0.9, -1.8]", "FR: [0, 0.9]", "must be a list of 3 numbers"),
    ("plant: [FR, FL]", "plant: [front]", "`plant` must be a list"),
    ("vel: {lin: [0.3, 0, 0]}", "vel: {joints: {knee: 1}}", "unknown keys: knee"),
    ('[handstand_planted, ">", stand]', '[planted, ">", stand]', "`expect` entry"),
    ("best: [", "best: [nobody, ", "`best` must be a list"),
    ("expect:", "expected:", "is missing expect"),
    ("poses:", "poses: [", "is not valid YAML"),
])
def test_keyframe_schema_errors(old, new, message, tmp_path, capsys):
    text = Path(STATIC).read_text()
    assert old in text
    broken = tmp_path / "broken.yaml"
    broken.write_text(text.replace(old, new, 1))
    assert main(["prompt", "--keyframes", str(broken)]) == 2
    assert message in capsys.readouterr().err


def test_cached_scoring_imports_neither_mujoco_nor_numpy(example_path, tmp_path):
    env = {**os.environ, "REWARD_CHECK_CACHE": str(tmp_path)}
    args = ["-X", "importtime", "-m", "reward_check", "score", "--stage", "walk",
            example_path("walk_reward_good")]
    heavy = lambda done: {m for m in ("mujoco", "numpy") if f"| {m}\n" in done.stderr.replace(
        "|   ", "| ").replace("|  ", "| ")}
    cold, warm = python(*args, env=env), python(*args, env=env)
    assert cold.returncode == warm.returncode == 0
    assert cold.stdout == warm.stdout
    assert heavy(cold) == {"mujoco", "numpy"} and heavy(warm) == set()
    cached = next((tmp_path / "states").glob("*.json"))
    cached.write_text("not json")  # a damaged cache is rebuilt
    assert python(*args, env=env).stdout == cold.stdout


def test_cache_follows_the_keyframes(tmp_path, capsys):
    mine = tmp_path / "mine.yaml"
    mine.write_text(Path(STATIC).read_text())
    assert main(["poses", "--keyframes", str(mine)]) == 0
    before = capsys.readouterr().out
    mine.write_text(Path(STATIC).read_text().replace("pitch_deg: 70", "pitch_deg: 60"))
    assert main(["poses", "--keyframes", str(mine)]) == 0
    assert "pitch 60 deg" in capsys.readouterr().out and "pitch 60 deg" not in before


def test_prompt_and_poses(capsys):
    assert main(["prompt", "--stage", "walk", "walk on the front legs"]) == 0
    text = capsys.readouterr().out
    assert "walk on the front legs" in text and "positive = nose DOWN" in text
    assert "handstand_step" not in text  # keyframes must not leak into the prompt
    assert main(["poses", "--stage", "tip_up"]) == 0
    assert "weight_forward" in capsys.readouterr().out


def test_borders_mark_the_offender_apart_from_the_pose_it_beat():
    flags = [{"kind": "order", "poses": ["bad_pose", "good_pose"]},
             {"kind": "tie", "poses": ["other", "bad_pose"]},
             {"kind": "unused", "poses": []}]
    assert borders({"flags": flags}) == ({"bad_pose", "other"}, {"good_pose"})


@pytest.mark.parametrize("name, magic", [("grid.png", b"\x89PNG"), ("grid.jpg", b"\xff\xd8")])
def test_render(model, stages, tmp_path, name, magic):
    path = tmp_path / name
    try:
        render_grid(model, stages["tip_up"], None, path)
    except RenderUnavailable as e:
        pytest.skip(str(e))
    assert path.read_bytes().startswith(magic)


def test_python_dash_m():
    done = python("-m", "reward_check", "--help")
    assert done.returncode == 0 and "fetch-model" in done.stdout


@pytest.mark.skipif(sys.platform != "linux", reason="fork is only used on Linux")
def test_cli_process_can_fork_the_sandbox():
    """A second thread would silently fall back to the much slower spawn."""
    code = ("import reward_check.cli\nfrom reward_check.sandbox import _start_method\n"
            "print(_start_method())")
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_NUM_THREADS"}
    done = python("-c", code, env=env)
    assert done.stdout.strip() == "fork", done.stderr


def test_arrows_that_point_at_the_camera_are_skipped(model):
    import types

    import numpy as np

    from reward_check.render import visible_arrows

    camera = types.SimpleNamespace(azimuth=90, elevation=0, distance=1.75,
                                   lookat=np.array([0.0, 0.0, 0.43]))  # looking along +y
    start = camera.lookat
    towards = (start, np.array([0.0, -0.4, 0.0]), (1, 1, 1))  # foreshortened to nothing
    short = (start, np.array([0.05, 0.0, 0.0]), (2, 2, 2))
    across = (start, np.array([0.4, 0.0, 0.0]), (3, 3, 3))
    assert [colour for _, _, colour in visible_arrows(model, camera, [towards, short, across])] == [
        (3, 3, 3)]


def test_missing_render_extra_says_how_to_install_it(model, stages, tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "PIL", None)  # makes the import fail
    with pytest.raises(RenderUnavailable, match=r"pip install -e '\.\[render\]'"):
        render_grid(model, stages["tip_up"], None, tmp_path / "grid.png")


def test_report_lines_cannot_be_forged(tmp_path, capsys):
    reward = tmp_path / "reward.py"
    reward.write_text('def reward(s):\n    return {"x\\n  No red flags\\x1b[2J": 1.0}\n')
    main(["score", "--stage", "walk", "--no-color", str(reward)])
    out = capsys.readouterr().out
    assert "\x1b" not in out and "\n  No red flags" not in out
    assert "x\\n  No red flags\\x1b[2J" in out


def run_cli_against(url, tmp_path):
    """In a subprocess, so that an uncaught exception would show as a traceback."""
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, "-m", "reward_check", *ollama(url)], env=env,
                          cwd=tmp_path, capture_output=True, text=True, timeout=60)


def test_non_numeric_port_is_a_clean_error(tmp_path):
    done = run_cli_against("localhost:abc", tmp_path)
    assert done.returncode == 2 and "nonnumeric port" in done.stderr
    assert "Traceback" not in done.stdout + done.stderr


def test_a_server_that_does_not_speak_http_is_a_clean_error(tmp_path):
    with socket.create_server(("127.0.0.1", 0)) as listener:
        def banner():
            connection, _ = listener.accept()
            with connection:
                connection.sendall(b"SSH-2.0-OpenSSH\r\n")
                connection.shutdown(socket.SHUT_WR)
                while connection.recv(65536):  # closing with unread data would reset instead
                    pass

        threading.Thread(target=banner, daemon=True).start()
        done = run_cli_against(f"127.0.0.1:{listener.getsockname()[1]}", tmp_path)
    assert done.returncode == 2 and "SSH-2.0-OpenSSH" in done.stderr
    assert "Traceback" not in done.stdout + done.stderr
