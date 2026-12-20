// Pi 1.10 TUI for the background worker. No model-visible tools or chat prompts.
import { execFile } from "node:child_process";
import { isAbsolute, resolve } from "node:path";
import { promisify } from "node:util";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";

const runFile = promisify(execFile);
const ID = /^[A-Za-z0-9][A-Za-z0-9_-]{0,62}$/;
const TARGET = /^[A-Za-z0-9][A-Za-z0-9_-]{0,62}\/[A-Za-z0-9][A-Za-z0-9_-]{0,62}:[A-Za-z0-9][A-Za-z0-9_-]{0,62}$/;
const LEVEL = /^(off|minimal|low|medium|high|xhigh|max)$/;
const PROVIDER = /^[a-zA-Z0-9][a-zA-Z0-9._-]{0,62}$/;
const MODEL = /^[a-zA-Z0-9][a-zA-Z0-9._+@:/-]{0,199}$/;
const STATES = new Map(Object.entries({
    queued: "排队中", preparing: "正在准备", inferring: "正在推理", tool: "正在执行工具",
    running: "运行中", paused: "已暂停", stopped: "已停止", budget: "达到用量上限", done: "已交付",
}));
const auto = process.env.BUILDING_SUPERVISE === "1";
const HELP = (auto ? "自主模式 · 两阶段建模，累计软上限 18 万输出 token，必要时额外一次选版（至多 16384）。\n" : "") + "已录入 Go 密钥可直接开始。/login 可添加账号，/model 选模型，/thinking 选推理强度。\n/refine 项目/批次:编号 [任务名] 开始精修，/attach 任务名 接手已有任务。";
const SECRET = /(?:bearer|api[-_]?key|password|secret|token|sk-[\w-]{6,}|[A-Za-z0-9]{36,})/i;

type Model = Pick<NonNullable<ExtensionContext["model"]>, "id" | "provider">;
type Choice = { model: string; level: string };
type Binding = { job: string; seen?: Choice };

function choose(model: Model | undefined, level?: string): Choice | undefined {
    if (!model || !level || !LEVEL.test(level) || model.provider === "unknown" ||
        !PROVIDER.test(model.provider) || !MODEL.test(model.id)) return;
    return { model: model.provider + "/" + model.id, level };
}

async function agent(...args: string[]) {
    const root = process.env.BA_ROOT;
    if (!root || !isAbsolute(root) || resolve(root) !== process.cwd()) throw Error();
    // Fixed executable, discrete argv, and no command interpolation. Never echo
    // child errors: execFile can include the command line and stderr in them.
    const supervise = auto && args[0] === "start";
    const { stdout } = await runFile(supervise ? "./autonomous" : "./agent", supervise ? args.slice(1) : args, {
        cwd: root, shell: false, encoding: "utf8", timeout: 60_000, maxBuffer: 256 * 1024,
    });
    return stdout;
}

function field(value: unknown) {
    if (!value) return "—";
    // Only display compact, non-secret status fields. Never dump raw logs,
    // freeform error messages, terminal controls, or unknown JSON properties.
    return typeof value === "string" && /^[\p{Script=Han}A-Za-z0-9_./:@+ -]{1,208}$/u.test(value)
        && !SECRET.test(value) ? value : "已省略";
}

async function progress(job: string) {
    const s = JSON.parse(await agent("status", job));
    if (s.job !== job || !Number.isSafeInteger(s.calls) || s.calls < 0) throw Error();
    return [
        `任务 ${field(job)}  ·  ${field(s.target)}  ·  ${STATES.get(s.state) ?? field(s.state)}`,
        `当前 ${field(s.current)}  ·  推理 ${field(s.thinking)}`,
        `已选 ${field(s.requested)}  ·  推理 ${field(s.requested_thinking)}`,
        `调用 ${s.calls} 次  ·  版本 ${field(s.rev)}  ·  最近 ${field(s.last)}${Number.isSafeInteger(s.output) ? "  ·  输出 " + s.output : ""}`,
        `交付 ${field(s.delivery)}` + (s.error ? "  ·  后台报告异常，请检查任务记录。" : ""),
    ].join("\n");
}

export default function buildingUI(pi: ExtensionAPI) {
    let binding: Binding | undefined;
    let pending = Promise.resolve();
    let ready = false;
    const choice = (ctx: ExtensionContext) => choose(ctx.model, ctx.thinkingLevel ?? pi.getThinkingLevel());
    const needModel = "请先用 /login 登录，并通过 /model 和 /thinking 选择模型与推理强度。";
    const needJob = "尚未绑定任务。请用 /attach 任务名 或 /refine 开始。";

    function panel(ctx: ExtensionContext, job?: string, note?: string) {
        ctx.ui.setStatus("building-agent", job ? "精修 · " + field(job) : "建筑精修 · 未绑定");
        ctx.ui.setWidget("building-agent", job
            ? [`任务 ${field(job)}  ·  ${note ?? "后台设置未变。更改模型或推理强度，会把 Pi 当前模型和推理档一起应用。"}`,
               "/progress 查看进度    /applymodel 应用当前选择    /resumejob 继续    /detach 解绑"]
            : ["/refine 项目/批次:编号 [任务名]    /attach 任务名    /model 选择模型    /thinking 推理强度"]);
    }

    function bind(ctx: ExtensionContext, job?: string, note?: string) {
        binding = job ? { job, seen: choice(ctx) } : undefined;
        panel(ctx, job, note);
    }

    // Serialize tmux starts, attaches and switches. Capturing the binding
    // prevents a delayed model event from changing the next job by mistake.
    function enqueue(ctx: ExtensionContext, error: string, action: () => Promise<void>) {
        if (!ready || ctx.mode !== "tui") return Promise.resolve();
        pending = pending.then(action).catch(() => { ctx.ui.notify(error, "error"); });
        return pending;
    }

    async function apply(ctx: ExtensionContext, to: Binding, selected: Choice) {
        try {
            await agent("switch", to.job, selected.model, selected.level);
        } catch (error) {
            panel(ctx, to.job, "切换未确认，请用 /progress 核对。");
            throw error;
        }
        // Pi's native /model status can replace a transient notification.
        panel(ctx, to.job, `已选择 ${field(selected.model)} · ${selected.level}。下次请求生效。`);
    }

    function changed(ctx: ExtensionContext, next: Choice | undefined) {
        const to = binding;
        if (!ready || !to || !next || ctx.mode !== "tui") return;
        if (to.seen?.model === next.model && to.seen.level === next.level) return;
        to.seen = next;
        return enqueue(ctx, "切换未确认。请检查模型能力和登录状态，用 /progress 核对后再 /applymodel。", async () => {
            if (binding === to) await apply(ctx, to, next);
        });
    }

    pi.on("session_start", (_event, ctx) => {
        pi.setActiveTools([]);
        ready = ctx.mode === "tui";
        if (!ready) return;
        bind(ctx);
        ctx.ui.notify("建筑精修控制台\n" + HELP, "info");
    });
    pi.on("session_shutdown", async () => {
        ready = false;
        await pending;
        binding = undefined;
    });
    pi.on("model_select", (event, ctx) => {
        if (!binding || !ready || ctx.mode !== "tui") return;
        const next = choose(event.model, ctx.thinkingLevel ?? pi.getThinkingLevel());
        // Pi can auto-select a default after login from its unknown placeholder.
        if (event.source === "restore" || !event.previousModel || event.previousModel.provider === "unknown") {
            binding.seen = next;
            if (event.source !== "restore") ctx.ui.notify("已选择登录后的默认模型。用 /applymodel 应用到当前任务。", "info");
            return;
        }
        if (event.source === "set" || event.source === "cycle") {
            if (!next) return panel(ctx, binding.job, "当前选择无效，请检查模型和推理档。");
            return changed(ctx, next);
        }
    });
    pi.on("thinking_level_select", (event, ctx) => {
        if (!binding || event.level === event.previousLevel) return;
        const next = choose(ctx.model, event.level);
        // Pi changes ctx.model before clamping the thinking level, then emits
        // model_select. Only standalone level changes are handled here.
        if (next && next.model === binding.seen?.model) return changed(ctx, next);
    });

    function command(name: string, description: string, failure: string,
                     action: (args: string[], ctx: ExtensionContext) => Promise<void>) {
        pi.registerCommand(name, {
            description,
            handler: (args, ctx) => enqueue(ctx, failure, async () => {
                if (/[\x00-\x1f\x7f-\x9f]/.test(args)) return ctx.ui.notify("参数包含无效字符。", "warning");
                const words = args.trim() ? args.trim().split(/ +/) : [];
                await action(words, ctx);
            }),
        });
    }

    command("refine", "开始精修并绑定任务", "启动未确认。请核对目标、任务名及模型登录状态。", async (args, ctx) => {
        const [target, job = "job_" + new Date().toISOString().replace(/\D/g, "")] = args;
        if (!target || args.length > 2 || !TARGET.test(target) || !ID.test(job)) {
            return ctx.ui.notify("用法  /refine 项目/批次:编号 [任务名]", "warning");
        }
        const selected = choice(ctx);
        if (!selected) return ctx.ui.notify(needModel, "warning");
        await agent("start", target, job, selected.model, selected.level);
        bind(ctx, job, `启动时使用 ${field(selected.model)} · ${selected.level}`);
        ctx.ui.notify(`已在后台启动 ${field(job)}，目标 ${field(target)}。退出本界面后任务仍会运行。`, "info");
    });
    command("attach", "绑定已有任务，保留后台模型", "未能读取任务。请核对任务名。", async (args, ctx) => {
        const [job] = args;
        if (args.length !== 1 || !ID.test(job)) return ctx.ui.notify("用法  /attach 任务名", "warning");
        const summary = await progress(job);
        bind(ctx, job);
        ctx.ui.notify(summary + "\n已绑定，原模型保持不变。可用 /applymodel 应用当前选择。", "info");
    });

    function bound(name: string, description: string, failure: string,
                   action: (ctx: ExtensionContext, task: Binding) => Promise<void>) {
        command(name, description, failure, async (words, ctx) => {
            if (words.length) return ctx.ui.notify(`/${name} 不需要参数。`, "warning");
            if (!binding) return ctx.ui.notify(needJob, "warning");
            await action(ctx, binding);
        });
    }
    bound("progress", "查看任务进度", "读取进度失败。", async (ctx, task) => {
        ctx.ui.notify("最近一次查询 " + new Date().toLocaleTimeString("zh-CN") + "\n" + await progress(task.job), "info");
    });
    bound("resumejob", "继续后台任务", "恢复未确认。请用 /progress 查看任务状态。", async (ctx, task) => {
        await agent("resume", task.job);
        ctx.ui.notify(`已提交恢复请求 · ${field(task.job)}`, "info");
    });
    bound("applymodel", "把当前模型和推理强度应用到任务", "应用未确认。请用 /progress 核对。", async (ctx, task) => {
        const selected = choice(ctx);
        if (!selected) return ctx.ui.notify(needModel, "warning");
        task.seen = selected;
        await apply(ctx, task, selected);
    });
    bound("detach", "解绑并保留后台进程", "解绑失败。", async (ctx, task) => {
        bind(ctx);
        ctx.ui.notify(`已解绑 ${field(task.job)}。后台任务状态不变。`, "info");
    });

    // Native /login, /model, /thinking and extension commands run before input.
    pi.on("input", (_event, ctx) => {
        if (ctx.mode === "tui") ctx.ui.notify("此界面只接受控制命令。\n" + HELP, "warning");
        return { action: "handled" };
    });
    pi.on("user_bash", () => ({ result: {
        output: "建筑精修控制台不执行终端命令。", exitCode: 1, cancelled: true, truncated: false,
    }}));
    pi.on("tool_call", () => ({ block: true, reason: "控制台不开放模型工具。" }));
    pi.on("cache_warming_decision", () => ({ action: "stop" }));
}
