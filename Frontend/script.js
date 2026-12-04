// ---------------------------------------------------------------------------
// Point this at your deployed FastAPI backend (no trailing slash).
// Locally:  "http://127.0.0.1:8000"
// ---------------------------------------------------------------------------
const API_BASE_URL = "https://ai-portfolio-project-3ujw.onrender.com";

const transcript = document.getElementById("transcript");
const composer = document.getElementById("composer");
const input = document.getElementById("question");
const sendBtn = document.getElementById("sendBtn");
const startTime = document.getElementById("startTime");
const chips = document.getElementById("chips");

let questionCount = 0;
let busy = false;

function formatTime() {
  return new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

function qLabel(n) {
  return "Q" + String(n).padStart(2, "0");
}

startTime.textContent = formatTime();

function addEntry({ type, label, text }) {
  const entry = document.createElement("div");
  entry.className = `entry ${type}`;

  const meta = document.createElement("div");
  meta.className = "entry-meta";
  meta.innerHTML = `<span class="q-index">${label}</span><span class="timestamp">${formatTime()}</span>`;

  const body = document.createElement("p");
  body.className = "entry-text";
  body.textContent = text;

  entry.appendChild(meta);
  entry.appendChild(body);
  transcript.appendChild(entry);
  transcript.scrollTop = transcript.scrollHeight;
  return entry;
}

function addTypingIndicator() {
  const entry = document.createElement("div");
  entry.className = "entry answer";
  entry.id = "typing-indicator";
  entry.innerHTML = `
    <div class="entry-meta"><span class="q-index">A</span><span class="timestamp">${formatTime()}</span></div>
    <p class="entry-text"><span class="typing"><span></span><span></span><span></span></span></p>
  `;
  transcript.appendChild(entry);
  transcript.scrollTop = transcript.scrollHeight;

  // Render's free tier sleeps when idle, so the first answer can be slow.
  return setTimeout(() => {
    const el = document.getElementById("typing-indicator");
    if (!el) return;
    const note = document.createElement("p");
    note.className = "slow-note";
    note.textContent = "Waking up the server, this can take up to a minute the first time.";
    el.appendChild(note);
    transcript.scrollTop = transcript.scrollHeight;
  }, 6000);
}

function removeTypingIndicator() {
  const el = document.getElementById("typing-indicator");
  if (el) el.remove();
}

async function askBackend(question, onChunk) {
  const response = await fetch(`${API_BASE_URL}/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
    try {
      const err = await response.json();
      if (err.detail) detail = err.detail;
    } catch (_) {}
    throw new Error(detail);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    onChunk(decoder.decode(value, { stream: true }));
  }
}

async function ask(question) {
  if (busy) return;
  busy = true;

  questionCount += 1;
  addEntry({ type: "question", label: qLabel(questionCount), text: question });

  // The suggestions have done their job once the chat has started.
  chips.hidden = true;

  input.value = "";
  input.disabled = true;
  sendBtn.disabled = true;
  const slowTimer = addTypingIndicator();

  let answerEntry = null;
  let fullText = "";

  try {
    await askBackend(question, (chunk) => {
      if (!answerEntry) {
        clearTimeout(slowTimer);
        removeTypingIndicator();
        answerEntry = addEntry({ type: "answer", label: "A", text: "" });
      }
      fullText += chunk;
      answerEntry.querySelector(".entry-text").textContent = fullText;
      transcript.scrollTop = transcript.scrollHeight;
    });
  } catch (err) {
    clearTimeout(slowTimer);
    removeTypingIndicator();
    addEntry({
      type: "error",
      label: "ERROR",
      text: "I couldn't reach the server just now. Please try again in a moment.",
    });
    console.error(err);
  } finally {
    busy = false;
    input.disabled = false;
    sendBtn.disabled = false;
    input.focus();
  }
}

composer.addEventListener("submit", (e) => {
  e.preventDefault();
  const question = input.value.trim();
  if (question) ask(question);
});

chips.addEventListener("click", (e) => {
  const chip = e.target.closest(".chip");
  if (chip) ask(chip.dataset.q);
});