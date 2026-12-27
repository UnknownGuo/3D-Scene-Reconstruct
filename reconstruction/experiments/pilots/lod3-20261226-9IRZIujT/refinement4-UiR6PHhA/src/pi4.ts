// The Pi session supplies typed control commands; no model is needed to run commands.
// All compute, provenance checks and batch handling live in the same ./agent program.
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import path from "node:path";
const invoke = promisify(execFile);
const help = "本地核查用 /lod3 及 /lod3-list。离线完整流程用 /lod3-build 运行名 场景/B楼号，可连续指定多栋。仅复现主版本用 /lod3-run。全新视觉请求用 /lod3-new。进度用 /lod3-status 运行名。对已完成的任务补连接件可用 /lod3-fit 运行名。屋面扩展后可用 /lod3-envelope 运行名。";
export default function setup(pi: any) {
  const root = process.env.V4;
  if (!root || !path.isAbsolute(root)) throw new Error("请从 ./agent pi 启动");
  const run = (name: string, description: string, argv: string[]) => {
    pi.registerCommand(name, {
      description,
      handler: async (content: string, ctx: any) => {
        if (/[^A-Za-z0-9_ /-]/.test(content)) return ctx.ui.notify("参数含无效字符。", "warning");
        const parts = content.trim() ? content.trim().split(/ +/) : [];
        try {
          const result = await invoke("/usr/bin/python3", [path.join(root, "src", "console4.py"), ...argv, ...parts], {
            cwd: root, timeout: 20000, maxBuffer: 65536, shell: false
          });
          ctx.ui.notify(result.stdout.trim(), "info");
        } catch (err: any) {
          ctx.ui.notify(String(err.stderr || "命令未完成，请检查参数与运行日志。").slice(0,900).trim(), "error");
        }
      }
    });
  };
  run("lod3","查看已验证的一栋，例如 /lod3 village_farm/B082",["show"]);
  run("lod3-list","按场景显示已登记楼号",["locations"]);
  run("lod3-build","从登记照片开始，离线生成主版、补件、屋面和外部细节四版",["launch","full"]);
  run("lod3-envelope","为已完成屋面扩展的任务补上外部细节",["launch","envelope"]);
  run("lod3-detail","对已交付任务生成或恢复补件版和扩展版",["launch","detail"]);
  run("lod3-run","重新提取原图观测，只接受完全匹配的缓存视觉回答",["launch","offline"]);
  run("lod3-new","从照片发起新的视觉请求，需 Codex CLI 登录并有可用额度",["launch","fresh"]);
  run("lod3-status","查看进度或结果路径",["status"]);
  run("lod3-fit","在已交付的任务上生成单独的推断连接件版本",["launch","finish"]);
  run("lod3-resume","恢复同名中断任务",["launch","resume"]);
  pi.on("session_start", async (_: any, ctx: any) => { if(ctx.mode==="tui")ctx.ui.notify(help,"info"); });
  pi.on("input", async (_: any, ctx: any) => { ctx.ui.notify(help, "info"); return { action: "handled" }; });
  pi.on("user_bash", () => ({result:{output:"请使用 /lod3 指令。",exitCode:1,cancelled:true,truncated:false}}));
  pi.on("tool_call", () => ({block:true,reason:"只开放本项目的核查与运行指令。"}));
  pi.on("cache_warming_decision",()=>({action:"stop"}));
}
