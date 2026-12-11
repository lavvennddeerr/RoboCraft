const state = {
  hr: 74,
  moving: false,
  countdown: 30,
  timerId: null,
  wavePhase: 0,
  wearerName: "هدى",
  locationText: "عمّان (32.5556, 35.8469)",
  hospitals: [
    { id: 1, name: "1. مستشفى الجامعة الأردنية", dist: "1.4 كم" },
    { id: 2, name: "2. المركز العربي الطبي", dist: "2.6 كم" },
    { id: 3, name: "3. مستشفى الإسراء", dist: "3.3 كم" },
  ],
};

const watchScreen = document.getElementById("watchScreen");
const statusDot = document.getElementById("statusDot");
const statusLabel = document.getElementById("statusLabel");
const hrValue = document.getElementById("hrValue");
const alertHrValue = document.getElementById("alertHrValue");
const activityBadge = document.getElementById("activityBadge");
const countdownNum = document.getElementById("countdownNum");
const hospitalList = document.getElementById("hospitalList");
const chosenHospitalName = document.getElementById("chosenHospitalName");
const callScriptBox = document.getElementById("callScriptBox");

const views = {
  home: document.getElementById("viewHome"),
  alert: document.getElementById("viewAlert"),
  escalation: document.getElementById("viewEscalation"),
  call: document.getElementById("viewCall"),
  profile: document.getElementById("viewProfile"),
};

function showView(name) {
  Object.entries(views).forEach(([key, el]) => {
    el.classList.toggle("active", key === name);
  });

  document.querySelectorAll(".dot").forEach((dot) => {
    dot.classList.toggle("active", dot.dataset.dot === name);
  });

  const isAlertState = name === "alert" || name === "escalation";
  watchScreen.classList.toggle("state-alert", isAlertState);
  statusDot.classList.toggle("danger", isAlertState);
  statusLabel.textContent = isAlertState ? "EMERGENCY" : "LIVE GUARD";
}

function updateClock() {
  const now = new Date();
  const hh = String(now.getHours()).padStart(2, "0");
  const mm = String(now.getMinutes()).padStart(2, "0");
  document.getElementById("clockTime").textContent = `${hh}:${mm}`;
}

function setVitals(hr, moving) {
  state.hr = hr;
  state.moving = moving;
  hrValue.textContent = hr;
  alertHrValue.textContent = hr;

  if (moving) {
    activityBadge.textContent = "حركة / تمرين";
    activityBadge.className = "pill pill-move";
  } else {
    activityBadge.textContent = "في وضع الراحة";
    activityBadge.className = "pill pill-rest";
  }
}

function stopCountdown() {
  if (state.timerId !== null) {
    clearInterval(state.timerId);
    state.timerId = null;
  }
}

function triggerEmergencyAlert(hr = 152) {
  stopCountdown();
  setVitals(hr, false);
  state.countdown = 30;
  countdownNum.textContent = state.countdown;
  showView("alert");

  state.timerId = setInterval(() => {
    state.countdown -= 1;
    countdownNum.textContent = state.countdown;
    if (state.countdown <= 0) {
      stopCountdown();
      openEscalationScreen();
    }
  }, 1000);
}

function openEscalationScreen() {
  hospitalList.innerHTML = "";
  state.hospitals.forEach((h) => {
    const btn = document.createElement("button");
    btn.className = "hospital-item";
    btn.innerHTML = `<span>${h.name}</span><span class="hospital-dist">${h.dist}</span>`;
    btn.addEventListener("click", () => startAiHospitalCall(h));
    hospitalList.appendChild(btn);
  });
  showView("escalation");
}

function startAiHospitalCall(hospital) {
  chosenHospitalName.textContent = hospital.name.replace(/^\d+\.\s*/, "");
  callScriptBox.textContent =
    `"مرحباً، هذا بلاغ طوارئ آلي من Live Guard AI. المريضة ${state.wearerName} تعاني من تسارع نبض مستمر أثناء الراحة بمعدل ${state.hr} نبضة/دقيقة. الموقع الحالي: ${state.locationText}. يرجى إرسال إسعاف."`;
  showView("call");
}

function resetToNormal() {
  stopCountdown();
  setVitals(74, false);
  showView("home");
}

/* رسم موجة نبض PPG متحركة داخل شاشة الساعة */
const canvas = document.getElementById("ppgCanvas");
const ctx = canvas.getContext("2d");

function drawPpgWave() {
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.strokeStyle = state.hr > 125 && !state.moving ? "#f87171" : "#38bdf8";
  ctx.lineWidth = 2;
  ctx.beginPath();

  const speed = (state.hr / 60) * 0.14;
  state.wavePhase += speed;

  for (let x = 0; x < w; x++) {
    const t = (x * 0.08) - state.wavePhase;
    const beat = Math.sin(t) + 0.45 * Math.sin(2 * t);
    const y = h / 2 - beat * 11;
    if (x === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  requestAnimationFrame(drawPpgWave);
}

/* ربط الأزرار داخل الساعة وخارجها */
document.getElementById("btnTriggerAlert").addEventListener("click", () => triggerEmergencyAlert(152));
document.getElementById("sideBtn").addEventListener("click", () => triggerEmergencyAlert(156));
document.getElementById("crownBtn").addEventListener("click", resetToNormal);

document.getElementById("btnOpenProfile").addEventListener("click", () => showView("profile"));
document.getElementById("btnBackHome").addEventListener("click", () => showView("home"));

document.getElementById("btnCancelExercise").addEventListener("click", () => {
  stopCountdown();
  setVitals(138, true);
  showView("home");
});

document.getElementById("btnCancelFalse").addEventListener("click", resetToNormal);
document.getElementById("btnSkipCountdown").addEventListener("click", () => {
  stopCountdown();
  openEscalationScreen();
});

document.getElementById("btnRefuseCall").addEventListener("click", resetToNormal);
document.getElementById("btnEndCall").addEventListener("click", resetToNormal);

/* أزرار المحاكاة الخارجية */
document.getElementById("simNormalBtn").addEventListener("click", resetToNormal);
document.getElementById("simExerciseBtn").addEventListener("click", () => {
  stopCountdown();
  setVitals(142, true);
  showView("home");
});
document.getElementById("simDangerBtn").addEventListener("click", () => triggerEmergencyAlert(152));

updateClock();
setInterval(updateClock, 1000);
drawPpgWave();