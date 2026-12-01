const form = document.querySelector("#image-form");
const fileInput = document.querySelector("#image-file");
const exampleIndex = document.querySelector("#example-index");
const previewImage = document.querySelector("#preview-image");
const uploadButton = document.querySelector("#upload-button");
const generateButton = document.querySelector("#generate-button");
const examples = [...document.querySelectorAll(".example")];
const statusMessage = document.querySelector("#status");
let objectURL;

const byId = (id) => document.getElementById(id);

function showStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.hidden = !message;
  statusMessage.classList.toggle("error", isError);
}

function setPreview(source) {
  if (objectURL) URL.revokeObjectURL(objectURL);
  objectURL = source.startsWith("blob:") ? source : undefined;
  previewImage.src = source;
  previewImage.hidden = false;
  byId("preview-empty").hidden = true;
}

function resetResult() {
  byId("process-empty").textContent = "生成后显示模型的创作构思";
  byId("notes-empty").textContent = "生成后显示模型的诗句简注";
  for (const name of ["poem", "process", "notes"]) {
    byId(`${name}-empty`).hidden = false;
    byId(`${name}-result`).hidden = true;
  }
  byId("review").hidden = true;
}

function showResult(result) {
  for (const [name, content] of [["process", result.thought], ["notes", result.note]]) {
    byId(`${name}-result`).textContent = content;
    byId(`${name}-result`).hidden = !content;
    byId(`${name}-empty`).hidden = Boolean(content);
    byId(`${name}-empty`).textContent = name === "process" ? "本次没有返回构思" : "本次没有返回备注";
  }
  byId("review").hidden = false;
  byId("poem-empty").hidden = true;
  byId("poem-result").hidden = false;
  byId("poem-title").textContent = result.title;
  byId("title-block").hidden = !result.title;
  byId("poem-body").textContent = result.poem;
  byId("selection").textContent = `生成了 ${result.drafts.length} 首，选用第 ${result.selected} 首。`;
  const scores = result.drafts.map(({ number, score, complete }) => {
    const item = document.createElement("li");
    item.classList.toggle("selected", number === result.selected);
    item.textContent = `第 ${number} 首 · ${score.toFixed(2)}${complete ? "" : " · 字段不完整"}`;
    return item;
  });
  byId("drafts").replaceChildren(...scores);
  byId("endings").textContent = result.endings.join("、");
  byId("rhyme-details").hidden = !result.endings.length;
  byId("rhyme").textContent = result.rhyme ?? "";
  byId("rhyme-group").hidden = !result.rhyme;
  showStatus(result.status, Boolean(result.status));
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
    setPreview(example.dataset.source);
    resetResult();
    showStatus("");
    setBusy(false);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (generateButton.disabled) return;
  const data = new FormData(form);
  resetResult();
  showStatus("正在生成构思、诗作和备注。");
  setBusy(true);
  try {
    const response = await fetch(form.action, { method: "POST", body: data });
    if (!response.headers.get("content-type")?.includes("application/json")) {
      throw new Error("赋诗服务暂时不可用，请稍后重试。");
    }
    const result = await response.json();
    if (!response.ok) throw new Error(result.error ?? "赋诗失败，请重试。");
    showResult(result);
  } catch (error) {
    showStatus(error.message, true);
  } finally {
    setBusy(false);
  }
});

if (exampleIndex.value) form.requestSubmit();
