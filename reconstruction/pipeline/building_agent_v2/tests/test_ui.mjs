// Offline integration with Pi's own extension loader. The executable, home,
// task store and credentials directory exist only inside a temporary fixture.
import assert from "node:assert/strict";
import { mkdtempSync, writeFileSync, readFileSync, existsSync, rmSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { test } from "node:test";

const root = fileURLToPath(new URL("../", import.meta.url));
const fixture = mkdtempSync(join(root, "tests/test_ui_"));
const self = process.execPath;
const cwd = process.cwd();
process.chdir(fixture);
process.on("exit", () => {
    process.chdir(cwd);
    rmSync(fixture, { recursive: true, force: true });
});
for (const k of Object.keys(process.env)) if (k !== "NODE_TEST_CONTEXT") delete process.env[k];
Object.assign(process.env, {
    BA_ROOT: fixture, HOME: fixture, PI_OFFLINE: "1", PI_CODING_AGENT_DIR: fixture,
    TMPDIR: fixture, JITI_FS_CACHE: "0", LANG: "C.UTF-8", PATH: "/usr/bin:/bin",
});
globalThis.fetch = async () => { throw new Error("offline test"); };

writeFileSync(join(fixture, "agent"), "#!" + self + "\n" + String.raw`
import fs from "node:fs";
const args = process.argv.slice(2);
const [action, job] = args;
fs.appendFileSync("calls", JSON.stringify(args) + "\n");
if (args.includes("missing") || args.includes("reject") || args.includes("bad/model")) {
    console.error("PRIVATE_CHILD_ERROR");
    process.exit(12);
}
if (action === "status") {
    console.log(JSON.stringify({
        job: job === "wrong" ? "other" : job,
        target: "site/batch:id", state: "running", calls: 7, current: "before/example",
        requested: "before/example", requested_thinking: "max", thinking: "high", rev: "v03",
        last: "PRIVATE_LOG\u001b[1;31m", delivery: "sk-private_1234567",
        apikey: "PRIVATE_CHILD_SECRET",
    }));
} else console.log("PRIVATE_CHILD_OUTPUT");
`, { mode: 0o700 });

const { loadExtensions } = await import("../node_modules/@earendil-works/pi-coding-agent/dist/core/extensions/loader.js");
const loaded = await loadExtensions([join(root, "tools/ui.ts")], fixture);
assert.deepEqual(loaded.errors, []);
const [ext] = loaded.extensions;
const messages = [];
let active;
const ctx = {
    mode: "tui",
    model: { provider: "local", id: "model-a" },
    thinkingLevel: "high",
    ui: {
        notify: (s, level) => messages.push([s, level]),
        setStatus: (_key, s) => messages.push([s, "status"]),
        setWidget: (_key, lines) => messages.push([lines.join(" "), "widget"]),
    },
};
loaded.runtime.setActiveTools = (tools) => { active = tools; };
loaded.runtime.getThinkingLevel = () => ctx.thinkingLevel;
function emit(event, data = {}) {
    const handlers = ext.handlers.get(event);
    assert.equal(handlers?.length, 1, event);
    return handlers[0]({ type: event, ...data }, ctx);
}
function command(name, args = "") {
    return ext.commands.get(name).handler(args, ctx);
}
function calls() {
    if (!existsSync("calls")) return [];
    return readFileSync("calls", "utf8").trim().split("\n").map(row => JSON.parse(row));
}
function info() {
    return messages.filter(([, level]) => level === "info").at(-1)?.[0];
}
function select(model, level, source) {
    const previousModel = ctx.model;
    const previousLevel = ctx.thinkingLevel;
    ctx.model = model;
    ctx.thinkingLevel = level;
    // Pi clamps the level before notifying model_select.
    const levelUpdate = emit("thinking_level_select", { level, previousLevel });
    const modelUpdate = emit("model_select", { previousModel, model, source });
    return Promise.all([levelUpdate, modelUpdate]);
}

test("native extension startup exposes control commands and no model tools", async () => {
    assert.deepEqual([...ext.commands.keys()].sort(), ["applymodel", "attach", "detach", "progress", "refine", "resumejob"]);
    assert.equal(ext.tools.size, 0);
    await emit("session_start", { reason: "startup" });
    assert.deepEqual(active, []);
    assert.deepEqual(await emit("input", { text: "do not send", source: "interactive" }), { action: "handled" });
    assert.equal((await emit("tool_call", { toolName: "bash" })).block, true);
    assert.equal((await emit("user_bash", { command: "do not run" })).result.cancelled, true);
    assert.equal((await emit("cache_warming_decision")).action, "stop");
    await select(ctx.model, "xhigh", "restore");
    await command("progress");
    assert.deepEqual(calls(), []);
});

test("attach reads status, ignores restored models and auto-login changes", async () => {
    await command("attach", "job_123");
    assert.match(info(), /before\/example/);
    assert.match(info(), /7 次/);
    assert.match(info(), /当前 before\/example  ·  推理 high/);
    assert.match(info(), /已选 before\/example  ·  推理 max/);
    await select({ provider: "unknown", id: "unknown" }, "off", "restore");
    await select({ provider: "local", id: "login-default" }, "medium", "set");
    assert.deepEqual(calls(), [["status", "job_123"]]);
    await command("applymodel");
    assert.deepEqual(calls().at(-1), ["switch", "job_123", "local/login-default", "medium"]);
});

test("model change with clamped level switches once, standalone levels also apply", async () => {
    const n = calls().length;
    await select({ provider: "router", id: "vendor/model-b:free" }, "high", "set");
    ctx.thinkingLevel = "max";
    await emit("thinking_level_select", { previousLevel: "high", level: "max" });
    await select({ provider: "local", id: "model-c" }, "xhigh", "cycle");
    await command("resumejob");
    await command("progress");
    assert.deepEqual(calls().slice(n), [
        ["switch", "job_123", "router/vendor/model-b:free", "high"],
        ["switch", "job_123", "router/vendor/model-b:free", "max"],
        ["switch", "job_123", "local/model-c", "xhigh"],
        ["resume", "job_123"], ["status", "job_123"],
    ]);
});

test("validation blocks shell syntax, path traversal, extra args, RPC and unbound calls", async () => {
    const n = calls().length;
    for (const arg of ["../../escape", "a/b:id x;id", "a/b:id x\nwhoami", "a/b:id extra args",
                       "x/y:z -flag", "x/y:z $(echo hi)", "x/../y:z"]) await command("refine", arg);
    for (const arg of ["a b", "../key", "a;cat", "-flag", "a".repeat(64)]) await command("attach", arg);
    for (const name of ["progress", "resumejob", "applymodel", "detach"]) await command(name, "--extra");
    ctx.mode = "rpc";
    await command("refine", "site/batch:B01");
    ctx.mode = "tui";
    await command("detach");
    await select({ provider: "other", id: "model-d" }, "low", "cycle");
    await command("applymodel");
    await command("resumejob");
    assert.equal(calls().length, n);
});

test("start binds on success only, errors preserve the previous target and never leak stdout or stderr", async () => {
    const n = calls().length;
    await command("refine", "site/batch:B01");
    const start = calls()[n];
    assert.match(start[2], /^job_\d+$/);
    assert.deepEqual(start, ["start", "site/batch:B01", start[2], "other/model-d", "low"]);
    await command("refine", "site/batch:B02 reject");
    await command("attach", "missing");
    await command("attach", "wrong");
    await command("progress");
    assert.deepEqual(calls().at(-1), ["status", start[2]]);
    await command("refine", "site/batch:B02 second-job");
    await select({ provider: "bad", id: "model" }, "max", "set");
    await command("progress");
    assert.deepEqual(calls().at(-1), ["status", "second-job"]);
    assert.ok(messages.some(([, level]) => level === "error"));
    assert.doesNotMatch(messages.map(row => row[0]).join("\n"), /PRIVATE_|sk-private|\u001b/);
});

test("queued switch cannot cross an attach or session restart", async () => {
    const n = calls().length;
    await Promise.all([command("attach", "third-job"), select({ provider: "last", id: "new" }, "low", "cycle")]);
    await emit("session_shutdown", { reason: "reload" });
    await emit("session_start", { reason: "reload" });
    await command("applymodel");
    await select({ provider: "other", id: "newer" }, "high", "set");
    assert.deepEqual(calls().slice(n), [["status", "third-job"]]);
});
