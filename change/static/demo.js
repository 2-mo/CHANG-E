const form = document.querySelector("#image-form");
const fileInput = document.querySelector("#image-file");
const exampleIndex = document.querySelector("#example-index");
const previewImage = document.querySelector("#preview-image");
const uploadButton = document.querySelector("#upload-button");
const generateButton = document.querySelector("#generate-button");
const examples = [...document.querySelectorAll(".example")];
const statusMessage = document.querySelector("#status");
const thoughtViewport = document.querySelector(".reasoning-body");
const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)");
let objectURL;
let verseStarted = false;
let thoughtStartedAt;

const byId = (id) => document.getElementById(id);

function showStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.hidden = !message;
  statusMessage.classList.toggle("error", isError);
}

function setPreview(source, cropBottom = false) {
  if (objectURL) URL.revokeObjectURL(objectURL);
  objectURL = source.startsWith("blob:") ? source : undefined;
  previewImage.toggleAttribute("data-crop-bottom", cropBottom);
  previewImage.src = source;
  previewImage.hidden = false;
  byId("preview-empty").hidden = true;
}

function resetResult() {
  verseStarted = false;
  thoughtStartedAt = undefined;
  byId("process-panel").open = false;
  byId("process-panel").hidden = true;
  byId("poem-panel").hidden = false;
  byId("process-empty").textContent = "等待模型开始构思";
  byId("process-duration").hidden = true;
  byId("poem-empty").textContent = "选择一张图片来赋诗";
  showThought("");
  showPoem("", "");
  showNote("");
  byId("review").hidden = true;
}

function beginAttempt(message) {
  resetResult();
  byId("process-panel").hidden = false;
  byId("process-panel").open = true;
  byId("poem-panel").hidden = true;
  showStatus(message);
}

function updateThoughtFade() {
  const { scrollTop, scrollHeight, clientHeight } = thoughtViewport;
  thoughtViewport.classList.toggle("more-above", scrollTop > 2);
  thoughtViewport.classList.toggle("more-below", clientHeight > 0 && scrollHeight - scrollTop - clientHeight > 2);
}

function showThought(thought) {
  const following = thoughtViewport.scrollHeight - thoughtViewport.scrollTop - thoughtViewport.clientHeight < 24;
  byId("process-result").textContent = thought;
  byId("process-result").hidden = !thought;
  byId("process-empty").hidden = Boolean(thought);
  byId("process-peek").textContent = thought.replace(/\s+/g, " ").trim();
  byId("process-peek").hidden = !thought;
  if (!verseStarted && following) thoughtViewport.scrollTop = thoughtViewport.scrollHeight;
  updateThoughtFade();
}

function annotatedText(text, hints = []) {
  if (!hints.length) return [text];
  const readings = new Map(hints);
  return Array.from(text, (character, index) => {
    const syllable = readings.get(index);
    if (!syllable) return character;
    const ruby = document.createElement("ruby");
    const reading = document.createElement("rt");
    reading.lang = "zh-Latn";
    reading.textContent = syllable;
    ruby.append(character, reading);
    return ruby;
  });
}

function showPoem(title, poem, hints = {}) {
  byId("poem-result").hidden = !(title || poem);
  byId("poem-empty").hidden = Boolean(title || poem);
  if (title) byId("poem-title").replaceChildren("《", ...annotatedText(title, hints.title), "》");
  else byId("poem-title").replaceChildren();
  byId("poem-title").hidden = !title;
  byId("poem-body").replaceChildren(...annotatedText(poem, hints.poem));
}

function showNote(note, finished = false) {
  const missing = finished && !note;
  byId("notes-panel").hidden = !(note || finished);
  byId("notes-result").classList.toggle("empty", missing);
  byId("notes-result").textContent = missing ? "本次未生成备注" : note;
}

async function startPoem() {
  if (verseStarted) return;
  const thoughtEndedAt = performance.now();
  const panel = byId("process-panel");
  if (panel.open && !byId("process-result").hidden && !reducedMotion.matches) {
    await thoughtViewport.animate({ opacity: [1, 0] }, { duration: 140, easing: "ease-out" }).finished;
  }
  verseStarted = true;
  thoughtViewport.scrollTop = 0;
  if (thoughtStartedAt !== undefined) {
    const seconds = (thoughtEndedAt - thoughtStartedAt) / 1000;
    byId("process-duration").textContent = seconds < 1 ? "< 1 秒" : `${Math.round(seconds)} 秒`;
    byId("process-duration").hidden = false;
  }
  panel.open = false;
  byId("poem-panel").hidden = false;
}

async function showDelta(section, content) {
  if (!content) return;
  if (section === "thought") {
    thoughtStartedAt ??= performance.now();
    showThought(content);
    showStatus("正在构思…");
  } else if (section === "verse") {
    const title = content.match(/^《([^》\n]+)》/);
    showStatus("正在写诗…");
    if (!title && content.startsWith("《") && !content.includes("\n")) return;
    await startPoem();
    if (title) showPoem(title[1], content.slice(title[0].length).trimStart());
    else showPoem("", content);
  } else if (section === "note") {
    showNote(content);
    showStatus("正在写备注…");
  }
}

async function showResult(result, elapsedSeconds) {
  await startPoem();
  showThought(result.thought);
  byId("process-empty").textContent = "本次没有返回构思";
  showPoem(result.title, result.poem, result.pronunciations);
  showNote(result.note, true);
  byId("review").hidden = !result.poem;
  byId("score").textContent = result.drafts[0].score.toFixed(2);
  const tone = result.review.tone_percent;
  byId("tone-match").textContent = tone === null ? "—" : `${tone}%`;
  byId("generation-time").textContent = `${elapsedSeconds.toFixed(2)} 秒`;
  showStatus(result.status, Boolean(result.status));
}

async function readReply(response, startedAt) {
  if (!response.ok) {
    const result = await response.json().catch(() => ({}));
    throw new Error(result.error ?? "赋诗失败，请重试。");
  }
  if (!response.headers.get("content-type")?.includes("application/x-ndjson")) {
    throw new Error("赋诗服务暂时不可用，请稍后重试。");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const parts = { thought: "", verse: "", note: "" };
  let buffer = "";
  let finished = false;
  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.type === "delta") {
          parts[event.section] += event.text;
          await showDelta(event.section, parts[event.section].trimStart());
        } else if (event.type === "result") {
          await showResult(event.result, (performance.now() - startedAt) / 1000);
          finished = true;
        } else if (event.type === "retry") {
          for (const section of Object.keys(parts)) parts[section] = "";
          beginAttempt("正在重新生成五律…");
        } else if (event.type === "error") {
          throw new Error(event.error);
        }
      }
      if (done) {
        if (finished) return;
        throw new Error("输出中断，可以重新生成。");
      }
    }
  } finally {
    if (!finished) await reader.cancel().catch(() => {});
  }
}

function setBusy(busy) {
  form.setAttribute("aria-busy", String(busy));
  for (const control of [uploadButton, fileInput, ...examples]) control.disabled = busy;
  generateButton.disabled = busy || !(fileInput.files.length || exampleIndex.value);
  generateButton.textContent = busy ? "正在赋诗…" : "赋诗";
}

uploadButton.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  exampleIndex.value = "";
  for (const example of examples) example.setAttribute("aria-pressed", "false");
  setPreview(URL.createObjectURL(file));
  resetResult();
  showStatus("");
  setBusy(false);
});

for (const example of examples) {
  example.addEventListener("click", () => {
    fileInput.value = "";
    exampleIndex.value = example.dataset.example;
    for (const item of examples) item.setAttribute("aria-pressed", String(item === example));
    setPreview(example.dataset.source, example.hasAttribute("data-crop-bottom"));
    resetResult();
    showStatus("");
    setBusy(false);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (generateButton.disabled) return;
  const data = new FormData(form);
  beginAttempt("等待模型开始构思…");
  setBusy(true);
  try {
    const startedAt = performance.now();
    const response = await fetch(form.action, { method: "POST", body: data });
    await readReply(response, startedAt);
  } catch (error) {
    resetResult();
    byId("poem-empty").textContent = "点击「赋诗」重新生成";
    showStatus(error.message, true);
  } finally {
    setBusy(false);
  }
});

thoughtViewport.addEventListener("scroll", updateThoughtFade, { passive: true });
byId("process-panel").addEventListener("toggle", updateThoughtFade);
new ResizeObserver(updateThoughtFade).observe(thoughtViewport);

if (exampleIndex.value) form.requestSubmit();
