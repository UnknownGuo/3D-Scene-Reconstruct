"""Native Pi TUI smoke test. All writable paths and fake providers are in a
disposable, network-isolated mount namespace. No external login or API calls.
Run with python3 -B tests/test_ui_pty.py in the project root.
"""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys


def sandbox():
    root = Path(__file__).resolve().parents[1]
    return subprocess.call([
        "/usr/bin/bwrap", "--unshare-all", "--unshare-user", "--disable-userns",
        "--die-with-parent", "--new-session", "--cap-drop", "ALL", "--clearenv",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
        "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
        "--ro-bind", shutil.which("node"), "/node",
        "--ro-bind", str(root / "node_modules"), "/node_modules",
        "--ro-bind", str(root / "tools/ui.ts"), "/tools/ui.ts",
        "--ro-bind", str(Path(__file__).resolve()), "/test.py",
        "--setenv", "PATH", "/usr/bin:/bin", "--setenv", "HOME", "/tmp",
        "--setenv", "LANG", "C.UTF-8", "--setenv", "TERM", "xterm-256color",
        "--setenv", "PI_OFFLINE", "1", "--setenv", "PI_CODING_AGENT_DIR", "/tmp/pi",
        "--setenv", "BUILDING_SUPERVISE", "1" if "--autonomous" in sys.argv else "0",
        "--setenv", "BA_ROOT", "/tmp/work", "--chdir", "/tmp",
        "/usr/bin/python3", "-B", "/test.py",
    ], env={"PATH": "/usr/bin:/bin"})


def smoke():
    import pexpect
    folder = Path("/tmp/work")
    folder.mkdir()
    os.chdir(folder)
    Path("/tmp/pi").mkdir()
    config = {"providers": {}}
    for name, reasoning in [("fake-one", True), ("fake-two", False)]:
        config["providers"][name] = dict(
            baseUrl="http://127.0.0.1:9/v1", apiKey="fixture-only", api="openai-completions",
            models=[dict(id="example", reasoning=reasoning, input=["text", "image"],
                         thinkingLevelMap={"max": "max"} if reasoning else {})])
    Path("/tmp/pi/models.json").write_text(json.dumps(config))
    Path("agent").write_text('''#!/usr/bin/python3 -B
import json,sys
args=sys.argv[1:]
with open("calls","a") as f: print(json.dumps(args),file=f)
if args[0]=="status":
    print(json.dumps(dict(job=args[1],target="test/site:cube",state="running",calls=0,current="a/b",
                          requested="a/b",thinking="medium",last="ok",rev="r00",delivery="")))
''')
    Path("agent").chmod(0o700)
    if os.environ.get('BUILDING_SUPERVISE')=='1':
        Path("autonomous").write_text('#!/bin/bash\nset -eu\necho called > started\nexec ./agent start "$@"\n')
        Path("autonomous").chmod(0o700)
    args = ["/node_modules/.bin/pi", "--offline", "--no-tools", "--no-mcp",
            "--no-extensions", "--no-skills", "--no-prompt-templates",
            "--no-context-files", "--no-session", "--model", "fake-one/example:max", "-e", "/tools/ui.ts"]
    listing = subprocess.run(["/node", args[0], "--offline", "--list-models", "fake"], capture_output=True, text=True)
    assert listing.returncode == 0 and "fake-one" in listing.stdout and "fake-two" in listing.stdout
    proc = pexpect.spawn("/node", args, encoding="utf8", codec_errors="replace",
                        dimensions=(45, 150), timeout=6)
    proc.delaybeforesend = .025

    def wait_for(text):
        proc.expect_exact(text)

    def pick(provider):
        enter("/model " + provider + "/example")
        proc.send("\r")  # Accept Pi's native completion, then submit.
        result = proc.expect_exact(["已选择 " + provider, "Enter to select"])
        if result == 1:
            proc.send("\r")
            wait_for("已选择 " + provider)

    def enter(line):
        proc.send(line)
        proc.send("\r")

    def calls():
        return [json.loads(x) for x in Path("calls").read_text().splitlines()]

    try:
        wait_for("建筑精修控制台")
        assert not Path("calls").exists()
        enter("/attach job1")
        wait_for("已绑定，原模型保持不变")
        assert calls() == [["status", "job1"]]
        enter("/applymodel")
        wait_for("已选择 fake-one/example · max")
        pick("fake-two")
        pick("fake-one")
        enter("/thinking low")
        proc.send("\r")
        wait_for("fake-one/example · low")
        enter("/progress")
        wait_for("最近")
        enter("/detach")
        wait_for("已解绑")
        enter("/refine test/site:cube mockjob")
        wait_for("已在后台启动")
        enter("/resumejob")
        wait_for("已提交恢复请求")
        enter("harmless input")
        wait_for("此界面只接受控制命令")
        enter("!echo harmless")
        wait_for("控制台不执行终端命令")
        expected = [
            ["status", "job1"],
            ["switch", "job1", "fake-one/example", "max"],
            ["switch", "job1", "fake-two/example", "off"],
            # No persisted defaults. Pi carries over the previous effective
            # level until the user explicitly requests /thinking again.
            ["switch", "job1", "fake-one/example", "off"],
            ["switch", "job1", "fake-one/example", "low"],
            ["status", "job1"],
            ["start", "test/site:cube", "mockjob", "fake-one/example", "low"],
            ["resume", "mockjob"],
        ]
        assert calls() == expected, calls()
        assert Path('started').exists() == (os.environ.get('BUILDING_SUPERVISE')=='1')
        print("Pi CLI smoke passed in isolated PTY:", len(expected), "offline worker calls.")
    except (pexpect.TIMEOUT, pexpect.EOF):
        print("Sent", calls() if Path("calls").exists() else [])
        raise
    finally:
        proc.close(force=True)


if __name__ == "__main__":
    if Path(__file__) == Path("/test.py"):
        smoke()
    else:
        sys.exit(sandbox())
