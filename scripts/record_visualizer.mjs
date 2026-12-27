/** Record visualizer.html frame by frame through the Chrome DevTools protocol.
 *
 *   node record_visualizer.mjs page.html --out film.mp4 [--jobs 8]
 *   node record_visualizer.mjs page.html --stills 6,17 --out folder
 *
 * The page draws exactly the frame it is asked for, so the film does not depend on machine speed.
 */
import { spawn, execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { parseArgs } from "node:util";

const FPS = 30;
const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: { out: { type: "string" }, jobs: { type: "string", default: "8" }, stills: { type: "string" } },
});
const address = pathToFileURL(resolve(positionals[0])).href;
const browser = process.env.CHROME ?? ["/usr/bin/google-chrome", "/usr/bin/chromium"].find(existsSync);
if (!browser) throw new Error("Chrome or Chromium not found; set CHROME to its path");

const wait = (ms) => new Promise((done) => setTimeout(done, ms));
const work = mkdtempSync(join(tmpdir(), "visualizer-"));
const started = [];

/** Start one browser process and return the address of its DevTools server. */
async function launch(name) {
  const profile = join(work, name);
  started.push(spawn(browser, ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
    "--no-first-run", "--hide-scrollbars", "about:blank"], { stdio: "ignore" }));
  for (let i = 0; i < 200; i += 1) {
    const file = join(profile, "DevToolsActivePort");
    const port = existsSync(file) && readFileSync(file, "utf8").split("\n")[0];
    if (port) return `http://127.0.0.1:${port}`;
    await wait(100);
  }
  throw new Error("Chrome did not start");
}

async function openPage(base) {
  const target = await (await fetch(`${base}/json/new?${encodeURIComponent(address)}`, { method: "PUT" })).json();
  const socket = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((done, fail) => { socket.onopen = done; socket.onerror = fail; });
  const pending = new Map();
  let next = 0;
  socket.onmessage = ({ data }) => {
    const reply = JSON.parse(data);
    pending.get(reply.id)?.(reply);
    pending.delete(reply.id);
  };
  const evaluate = async (expression) => {
    const id = (next += 1);
    const reply = await new Promise((done) => {
      pending.set(id, done);
      socket.send(JSON.stringify({ id, method: "Runtime.evaluate",
        params: { expression, awaitPromise: true, returnByValue: true } }));
    });
    if (reply.result?.exceptionDetails) throw new Error(reply.result.exceptionDetails.exception?.description);
    return reply.result.result.value;
  };
  for (let i = 0; i < 100 && !(await evaluate("window.ready === true")); i += 1) await wait(100);
  return { evaluate, close: () => socket.close() };
}

async function image(page, seconds, type) {
  const url = await page.evaluate(`window.frame(${seconds}, "${type}")`);
  return Buffer.from(url.slice(url.indexOf(",") + 1), "base64");
}

async function segment(first, last, file, name) {
  const page = await openPage(await launch(name));
  const encoder = spawn("ffmpeg", ["-y", "-loglevel", "error", "-f", "image2pipe", "-c:v", "mjpeg",
    "-framerate", String(FPS), "-i", "-", "-c:v", "libx264", "-threads", "1", "-preset", "medium", "-crf", "18",
    "-vf", "scale=in_range=pc:out_range=tv:out_color_matrix=bt709,format=yuv420p", "-color_range", "tv",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", file], { stdio: ["pipe", "inherit", "inherit"] });
  const closed = new Promise((done, fail) => encoder.on("close", (code) => (code ? fail(new Error(`ffmpeg ${code}`)) : done())));
  for (let i = first; i < last; i += 1) {
    if (!encoder.stdin.write(await image(page, i / FPS, "image/jpeg"))) {
      await new Promise((done) => encoder.stdin.once("drain", done));
    }
  }
  encoder.stdin.end();
  await closed;
  page.close();
}

try {
  const base = await launch("first");
  if (values.stills) {
    const page = await openPage(base);
    for (const t of values.stills.split(",")) {
      writeFileSync(join(values.out, `still-${t.padStart(5, "0")}.png`), await image(page, Number(t), "image/png"));
    }
    page.close();
  } else {
    const page = await openPage(base);
    const total = Math.round((await page.evaluate("window.duration")) * FPS);
    page.close();
    const jobs = Number(values.jobs);
    const parts = Array.from({ length: jobs }, (_, i) => join(work, `part-${i}.mp4`));
    await Promise.all(parts.map((file, i) =>
      segment(Math.round((i * total) / jobs), Math.round(((i + 1) * total) / jobs), file, `job-${i}`)));
    const list = join(work, "parts.txt");
    writeFileSync(list, parts.map((file) => `file '${file}'`).join("\n"));
    execFileSync("ffmpeg", ["-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", list, "-c", "copy",
      "-movflags", "+faststart", values.out]);
    console.log(`${values.out}: ${total} frames, ${(total / FPS).toFixed(1)} s`);
  }
} finally {
  await Promise.all(started.map((chrome) => new Promise((done) => {
    if (chrome.exitCode !== null) { done(); return; }
    chrome.once("exit", done);
    chrome.kill();
  })));
  for (let i = 0; i < 20; i += 1) {  // Chrome's helper processes may still be writing
    try { rmSync(work, { recursive: true, force: true }); break; } catch { await wait(250); }
  }
}
