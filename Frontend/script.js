// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------
const API_BASE = window.location.protocol === "file:"
  ? "http://localhost:5001/api"
  : `${window.location.origin}/api`;

const PRESETS = {
  legit: {
    job_title: "Senior Software Engineer",
    company_profile: "Founded in 2005, our company has grown into a regional leader in logistics and supply chain services, employing over 400 people across three states.",
    description: "You will collaborate with cross-functional teams to deliver projects on schedule. This role reports to the department manager and works closely with three other team members.",
    requirements: "Bachelor's degree in a related field or equivalent experience required. 3+ years of relevant experience preferred. Strong written and verbal communication skills.",
    benefits: "We offer competitive salary, medical/dental/vision insurance, a 401(k) match, and paid time off.",
    has_company_logo: true, has_questions: true, telecommuting: false,
    has_salary_range: true, personal_email_domain: false, requires_upfront_payment: false,
  },
  scam: {
    job_title: "Work From Home - Earn $5000/Week!!!",
    company_profile: "",
    description: "No experience necessary, we provide full training and you can start earning immediately! This is a limited opportunity, apply now before spots fill up! Contact us right away, this offer will not last.",
    requirements: "No experience necessary.",
    benefits: "Flexible hours, unlimited earning potential, work from anywhere in the world!",
    has_company_logo: false, has_questions: false, telecommuting: true,
    has_salary_range: false, personal_email_domain: true, requires_upfront_payment: true,
  },
};

// ---------------------------------------------------------------------------
// DOM references
// ---------------------------------------------------------------------------
const form = document.getElementById("posting-form");
const runBtn = document.getElementById("run-btn");

const statusDot = document.getElementById("api-status-dot");
const statusText = document.getElementById("api-status-text");

const gaugeNeedle = document.getElementById("gauge-needle");
const gaugeScoreNum = document.getElementById("gauge-score-num");
const readoutTimestamp = document.getElementById("readout-timestamp");
const verdictBand = document.getElementById("verdict-band");
const verdictCopy = document.getElementById("verdict-copy");
const signalBars = document.getElementById("signal-bars");

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function collectPayload() {
  const data = new FormData(form);
  return {
    job_title: data.get("job_title") || "",
    company_profile: data.get("company_profile") || "",
    description: data.get("description") || "",
    requirements: data.get("requirements") || "",
    benefits: data.get("benefits") || "",
    has_company_logo: form.has_company_logo.checked ? 1 : 0,
    has_questions: form.has_questions.checked ? 1 : 0,
    telecommuting: form.telecommuting.checked ? 1 : 0,
    has_salary_range: form.has_salary_range.checked ? 1 : 0,
    personal_email_domain: form.personal_email_domain.checked ? 1 : 0,
    requires_upfront_payment: form.requires_upfront_payment.checked ? 1 : 0,
  };
}

function applyPreset(preset) {
  form.job_title.value = preset.job_title;
  form.company_profile.value = preset.company_profile;
  form.description.value = preset.description;
  form.requirements.value = preset.requirements;
  form.benefits.value = preset.benefits;
  form.has_company_logo.checked = preset.has_company_logo;
  form.has_questions.checked = preset.has_questions;
  form.telecommuting.checked = preset.telecommuting;
  form.has_salary_range.checked = preset.has_salary_range;
  form.personal_email_domain.checked = preset.personal_email_domain;
  form.requires_upfront_payment.checked = preset.requires_upfront_payment;
}

function setGauge(probability) {
  const angle = -90 + probability * 180;
  gaugeNeedle.style.transform = `rotate(${angle}deg)`;
  gaugeScoreNum.textContent = `${Math.round(probability * 100)}%`;
}

function setVerdict(band) {
  verdictBand.className = `verdict-band ${band}`;
  const copy = {
    low: "Reads like a normal job posting. No strong red flags detected.",
    medium: "A few unusual signals here. Worth verifying the company before applying.",
    high: "Strong scam signals detected. Avoid sharing personal or financial info with this poster.",
  };
  verdictBand.textContent = band === "low" ? "LIKELY REAL" : band === "medium" ? "USE CAUTION" : "LIKELY FAKE";
  verdictCopy.textContent = copy[band] || "";
}

function renderSignals(signals) {
  signalBars.innerHTML = "";
  if (!signals || signals.length === 0) {
    signalBars.innerHTML = `<li class="signal-empty">No strong signals detected either way.</li>`;
    return;
  }

  const maxAbs = Math.max(...signals.map((s) => Math.abs(s.impact)), 0.0001);

  signals.forEach((s) => {
    const li = document.createElement("li");
    const raises = s.impact >= 0; // positive impact = pushes toward "fake"
    const widthPct = Math.min(100, (Math.abs(s.impact) / maxAbs) * 50);

    li.className = "signal-row";
    li.innerHTML = `
      <span class="signal-name">${s.feature}</span>
      <span class="signal-value">${raises ? "+" : ""}${s.impact.toFixed(3)}</span>
      <div class="signal-track">
        <div class="signal-fill ${raises ? "raises" : "lowers"}" style="width: ${widthPct}%;"></div>
      </div>
    `;
    signalBars.appendChild(li);
  });
}

function formatTime() {
  const now = new Date();
  return now.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

// ---------------------------------------------------------------------------
// API calls
// ---------------------------------------------------------------------------
async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    if (!res.ok) throw new Error("bad status");
    statusDot.className = "status-dot online";
    statusText.textContent = "engine online";
  } catch (err) {
    statusDot.className = "status-dot offline";
    statusText.textContent = "engine offline — start backend/app.py";
  }
}

async function runPrediction(payload) {
  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.error || `Request failed (${res.status})`);
  }
  return res.json();
}

// ---------------------------------------------------------------------------
// Event wiring
// ---------------------------------------------------------------------------
document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => applyPreset(PRESETS[btn.dataset.preset]));
});

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  runBtn.disabled = true;
  runBtn.querySelector("span").textContent = "Scanning…";

  try {
    const payload = collectPayload();
    const result = await runPrediction(payload);

    setGauge(result.fraud_probability);
    setVerdict(result.risk_band);
    renderSignals(result.top_signals);
    readoutTimestamp.textContent = `last scanned ${formatTime()}`;
  } catch (err) {
    verdictBand.className = "verdict-band high";
    verdictBand.textContent = "ERROR";
    verdictCopy.textContent = err.message || "Something went wrong reaching the model.";
  } finally {
    runBtn.disabled = false;
    runBtn.querySelector("span").textContent = "Scan posting";
  }
});

// Initial state
checkHealth();
setInterval(checkHealth, 8000);
