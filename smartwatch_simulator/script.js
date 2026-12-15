const state = {
  hr: 74,
  moving: false,
  wavePhase: 0,
  streamTimer: null,
  sending: false,
  snapshot: null,
  location: null,
  geolocationWatchId: null,
  geolocationActive: false,
  geoError: "",
  view: "home",
  closeTimer: null,
  deadlineAt: null,
  resetting: false,
  answered: false,
};

const elements = {
  watchScreen: document.getElementById("watchScreen"),
  statusDot: document.getElementById("statusDot"),
  statusLabel: document.getElementById("statusLabel"),
  hrValue: document.getElementById("hrValue"),
  alertHrValue: document.getElementById("alertHrValue"),
  activityBadge: document.getElementById("activityBadge"),
  qualityBadge: document.getElementById("qualityBadge"),
  countdownNum: document.getElementById("countdownNum"),
  hospitalList: document.getElementById("hospitalList"),
  chosenHospitalName: document.getElementById("chosenHospitalName"),
  callScriptBox: document.getElementById("callScriptBox"),
  backendStatus: document.getElementById("backendStatus"),
  decisionMessage: document.getElementById("decisionMessage"),
  escalationStatus: document.getElementById("escalationStatus"),
  escalationDetail: document.getElementById("escalationDetail"),
  calibrationText: document.getElementById("calibrationText"),
};

const views = {
  home: document.getElementById("viewHome"),
  alert: document.getElementById("viewAlert"),
  escalation: document.getElementById("viewEscalation"),
  call: document.getElementById("viewCall"),
  profile: document.getElementById("viewProfile"),
};

function showView(name) {
  state.view = name;
  Object.entries(views).forEach(([key, element]) => {
    element.classList.toggle("active", key === name);
  });
  document.querySelectorAll(".dot").forEach((dot) => {
    dot.classList.toggle("active", dot.dataset.dot === name);
  });
  const isEmergency = name === "alert" || name === "escalation";
  elements.watchScreen.classList.toggle("state-alert", isEmergency);
  elements.statusDot.classList.toggle("danger", isEmergency);
}

function updateClock() {
  const now = new Date();
  document.getElementById("clockTime").textContent =
    `${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
  const weekday = now.toLocaleDateString("ar", { weekday: "long" });
  const dayMonth = now.toLocaleDateString("ar", { day: "numeric", month: "long" });
  document.getElementById("clockDate").textContent = `${weekday} • ${dayMonth}`;
}

function setVitals(hr, moving) {
  state.hr = hr;
  state.moving = moving;
  elements.hrValue.textContent = Math.round(hr);
  elements.alertHrValue.textContent = Math.round(hr);
  elements.activityBadge.textContent = moving ? "حركة / تمرين" : "في وضع الراحة";
  elements.activityBadge.className = moving ? "pill pill-move" : "pill pill-rest";
}

/* ---------------- location ---------------- */

const GEO_ERRORS = {
  1: "permission denied",
  2: "position unavailable (is Windows Location turned on?)",
  3: "timed out",
};

function setLocation(location) {
  state.location = location;
  const sourceLabel = "Live GPS";
  document.getElementById("locationSource").textContent =
    `${sourceLabel} • ${location.lat.toFixed(4)}, ${location.lon.toFixed(4)}`;
  document.getElementById("locationText").textContent =
    `${location.lat.toFixed(4)}, ${location.lon.toFixed(4)} (${sourceLabel})`;
}

// No fixed fallback position: without the browser's location the agent cannot search for
// hospitals, and the watch says so.
function showNoLocation() {
  state.location = null;
  const reason = state.geoError ? ` (${state.geoError})` : "";
  document.getElementById("locationSource").textContent =
    `الموقع غير متاح${reason}: لا يمكن البحث عن مستشفيات`;
  document.getElementById("locationText").textContent = `الموقع غير متاح${reason}`;
}

function useNoLocation(error) {
  const message =
    typeof error === "string"
      ? error
      : error && error.code
        ? GEO_ERRORS[error.code] || error.message
        : "";
  // A timeout or a temporarily unavailable position while GPS is already working is not a
  // reason to drop the location: keep the last real fix, the watch keeps running.
  if (state.geolocationActive && error && error.code && error.code !== 1) {
    console.warn("Geolocation hiccup, keeping last GPS fix:", message);
    return;
  }
  state.geolocationActive = false;
  state.geoError = message;
  console.warn("Geolocation unavailable:", state.geoError, error);
  if (state.geolocationWatchId !== null && navigator.geolocation) {
    navigator.geolocation.clearWatch(state.geolocationWatchId);
    state.geolocationWatchId = null;
  }
  showNoLocation();
  if (error && error.code && error.code !== 1) setTimeout(startGeolocation, 15000);
}

function acceptBrowserPosition(position) {
  const coordinates = position.coords;
  if (!Number.isFinite(coordinates.latitude) || !Number.isFinite(coordinates.longitude)) {
    useNoLocation("invalid coordinates received");
    return;
  }
  state.geolocationActive = true;
  state.geoError = "";
  setLocation({
    lat: coordinates.latitude,
    lon: coordinates.longitude,
    source: "browser_gps",
  });
  if (state.geolocationWatchId === null) {
    try {
      state.geolocationWatchId = navigator.geolocation.watchPosition(
        acceptBrowserPosition,
        useNoLocation,
        { enableHighAccuracy: false, maximumAge: 30000, timeout: 30000 },
      );
    } catch {
      useNoLocation("could not start location watching");
    }
  }
}

function startGeolocation() {
  if (!navigator.geolocation) {
    useNoLocation("geolocation not supported");
    return;
  }
  if (!window.isSecureContext) {
    useNoLocation("open the page via 127.0.0.1 or localhost");
    return;
  }
  navigator.geolocation.getCurrentPosition(
    acceptBrowserPosition,
    useNoLocation,
    { enableHighAccuracy: false, maximumAge: 30000, timeout: 20000 },
  );
}

/* ---------------- backend calls ---------------- */

async function postJson(path, data) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
  applySnapshot(payload);
  return payload;
}

let renderedHospitalsKey = "";

function renderHospitals(hospitals) {
  const key = JSON.stringify(hospitals);
  if (key === renderedHospitalsKey) return;
  renderedHospitalsKey = key;
  elements.hospitalList.replaceChildren();
  hospitals.forEach((hospital, index) => {
    const button = document.createElement("button");
    button.className = "hospital-item";
    button.type = "button";
    const name = document.createElement("span");
    name.textContent = hospital.name;
    const detail = document.createElement("span");
    detail.className = "hospital-dist";
    const emergency = hospital.emergency === true ? " • طوارئ" : "";
    detail.textContent = `${hospital.distance_km} كم${emergency} • موافقة على اتصال تجريبي`;
    button.append(name, detail);
    button.addEventListener("click", () => {
      postJson("/api/hospital-approval", { approved: true, hospital_index: index })
        .catch(showError);
    });
    elements.hospitalList.appendChild(button);
  });
}

function showProcessing() {
  elements.escalationStatus.textContent = "جارٍ المعالجة…";
  elements.escalationDetail.textContent = "نبحث عن أقرب مستشفى إن لزم";
  elements.hospitalList.replaceChildren();
  renderedHospitalsKey = "";
  showView("escalation");
}

function applySnapshot(snapshot) {
  state.snapshot = snapshot;
  renderConsent(snapshot);
  if (snapshot.phase !== "wearer_check") state.answered = false;

  if (!state.geolocationActive) {
    showNoLocation();
  } else if (state.location) {
    setLocation(state.location);
  }
  // The model is "enabled" while it answers; a job whose last answer was rejected is named,
  // so one rejected sentence does not hide that the other jobs still use the model.
  const jobsOnFallback = snapshot.llm && snapshot.llm.jobs
    ? Object.entries(snapshot.llm.jobs)
      .filter(([, job]) => job.mode !== "local model")
      .map(([name]) => name)
    : [];
  const llmText = snapshot.llm && snapshot.llm.enabled
    ? jobsOnFallback.length
      ? `local LLM enabled (template used for: ${jobsOnFallback.join(", ")})`
      : "local LLM enabled"
    : snapshot.llm && snapshot.llm.warning
      ? snapshot.llm.warning
      : "LLM fallback active";
  elements.backendStatus.textContent =
    `الوكيل متصل • ${snapshot.notifications} • ${snapshot.call_mode} • ${llmText}`;
  elements.statusLabel.textContent =
    snapshot.phase === "wearer_check" || snapshot.phase === "approval"
      ? "EMERGENCY"
      : snapshot.phase === "calibrating"
        ? "CALIBRATING"
        : "LIVE GUARD";

  if (snapshot.hr_bpm !== null) {
    setVitals(snapshot.hr_bpm, snapshot.movement_g >= 0.1);
  }
  const qualityNames = {
    ok: "إشارة واضحة",
    no_clear_pulse: "إشارة غير واضحة",
    invalid_values: "قيم غير صالحة",
    waiting: "بانتظار الحساسات",
  };
  elements.qualityBadge.textContent = snapshot.direct_reading
    ? DIRECT_LABEL
    : qualityNames[snapshot.quality] || snapshot.quality;
  elements.qualityBadge.className = snapshot.direct_reading
    ? "pill pill-warning"
    : snapshot.quality === "ok" ? "pill pill-ok" : "pill pill-warning";
  elements.decisionMessage.textContent =
    snapshot.message || (snapshot.phase === "calibrating" ? "جارٍ تعلم خط الأساس" : "بانتظار بيانات الحساسات");

  // the countdown number is driven by a local timer (see the interval at the bottom)
  state.deadlineAt =
    snapshot.countdown_seconds === null ? null : performance.now() + snapshot.countdown_seconds * 1000;

  if (snapshot.calibration) {
    const skipped = snapshot.calibration.skipped
      ? ` (تم تجاهل ${snapshot.calibration.skipped} قراءة خارج نطاق المعايرة)`
      : "";
    elements.calibrationText.textContent = snapshot.calibration.converged
      ? `تمت المعايرة: ${snapshot.profile.rest_min_bpm}–${snapshot.profile.rest_max_bpm} BPM`
      : `المعايرة: ${snapshot.calibration.count}/${snapshot.calibration.minimum} قراءة، ثبات ${snapshot.calibration.stable_streak}/${snapshot.calibration.required_stable_steps}${skipped}`;
  } else {
    elements.calibrationText.textContent = "الوضع العادي";
  }
  if (snapshot.limits) {
    const low = Math.round(snapshot.limits.rest_min_bpm);
    const high = Math.round(snapshot.limits.rest_max_bpm);
    document.getElementById("minBpmText").textContent = `${low} BPM`;
    document.getElementById("maxBpmText").textContent = `${high} BPM`;
    document.getElementById("persistText").textContent =
      `${Math.round(snapshot.limits.persist_seconds)} ثانية`;
    if (snapshot.mode === "normal") {
      document.getElementById("modeNormalBtn").textContent = `عادي (${low}–${high} BPM)`;
    }
  }

  if (snapshot.phase === "wearer_check") {
    document.getElementById("alertPrompt").textContent = snapshot.prompt;
    if (!state.answered) showView("alert");
  } else if (snapshot.phase === "approval") {
    // The wearer's watch only shows the status; the contact decides on their phone.
    elements.escalationStatus.textContent = "تم إبلاغ جهة الاتصال";
    elements.escalationDetail.textContent = "بانتظار موافقتها على الاتصال بالمستشفى";
    showView("escalation");
  } else if (
    snapshot.phase === "processing" &&
    (state.view === "alert" || state.view === "escalation")
  ) {
    showProcessing();
  } else if (snapshot.phase === "complete") {
    stopStream();
    const result = snapshot.result;
    if (result && result.outcome === "dismissed") {
      showView("home");
      if (!state.resetting) {
        state.resetting = true;
        postJson("/api/clear-case", {})
          .then(() => { vitals.setScenario("rest"); startStream(); })
          .catch(showError)
          .finally(() => { state.resetting = false; });
      }
    } else if (result && result.outcome === "hospital_called") {
      elements.chosenHospitalName.textContent = result.hospital || "المستشفى المختار";
      document.getElementById("callStatus").textContent = snapshot.call_is_real
        ? "تم الاتصال بعد الموافقة"
        : "تم تسجيل الموافقة (محاكاة)";
      document.getElementById("callNote").textContent = snapshot.call_is_real
        ? "مكالمة حقيقية إلى هاتف الفريق الذي يمثّل المستشفى. لم يتم الاتصال بالمستشفى نفسه."
        : "محاكاة فقط: لم يتم إجراء مكالمة هاتفية.";
      elements.callScriptBox.textContent =
        result.call_script || "تم تسجيل اتصال تجريبي بعد الموافقة.";
      showView("call");
    } else {
      const outcomeNames = {
        not_approved: "رفضت جهة الاتصال الاتصال بالمستشفى",
        approval_timeout: "لم تردّ جهة الاتصال في الوقت المحدد",
        no_hospital_found: "لم يتم العثور على مستشفى قريب",
        call_failed: "تعذّر إجراء المكالمة",
      };
      elements.escalationStatus.textContent = "انتهى الإجراء";
      elements.escalationDetail.textContent = result
        ? `${outcomeNames[result.outcome] || result.outcome} — العودة للقياس بعد لحظات`
        : "لم يتم إنشاء نتيجة للحالة";
      elements.hospitalList.replaceChildren();
      renderedHospitalsKey = "";
      showView("escalation");
      // No button on this screen: close the case by itself and resume normal measuring.
      if (!state.closeTimer) {
        state.closeTimer = setTimeout(() => {
          state.closeTimer = null;
          const phase = state.snapshot && state.snapshot.phase;
          if (phase === "complete") closeCase();
        }, 5000);
      }
    }
  } else if (snapshot.phase === "error") {
    stopStream();
    elements.escalationStatus.textContent = "تعذّر إكمال الإجراء";
    elements.escalationDetail.textContent = snapshot.error || "خطأ غير معروف";
    elements.hospitalList.replaceChildren();
    renderedHospitalsKey = "";
    showView("escalation");
  } else if (!views.profile.classList.contains("active")) {
    showView("home");
  }

  renderContactPanel(snapshot);
  renderNtfyPanel(snapshot);
  renderAgentPanel(snapshot.agent);
  renderContextPanel(snapshot.context);
  renderPerson(snapshot.person);

  if (snapshot.error) showError(new Error(snapshot.error));
  if (snapshot.audit_error) showError(new Error(snapshot.audit_error));
}

// The "Person" selector and expected vs actual pulse (textContent only; no subject details).
function renderPerson(person) {
  const select = document.getElementById("personSelect");
  const box = document.getElementById("personPulse");
  if (!person || !person.available) {
    select.disabled = true;
    box.hidden = true;
    return;
  }
  select.disabled = false;
  if (select.options.length !== person.options.length + 1) {
    while (select.options.length > 1) select.remove(1);
    person.options.forEach((option) => {
      const item = document.createElement("option");
      item.value = option.id;
      item.textContent = option.uses === "personal"
        ? `${option.id} (نموذج شخصي)`
        : `${option.id} (نموذج عام: الشخصي لم يكن أفضل)`;
      select.appendChild(item);
    });
  }
  const chosen = person.selected;
  if (document.activeElement !== select) select.value = chosen ? chosen.id : "default";
  vitals.setRest(chosen && chosen.resting_expected_bpm ? chosen.resting_expected_bpm : vitals.defaultRest);
  const details = document.getElementById("personDetails");
  if (!chosen) {
    box.hidden = true;
    details.hidden = true;
    return;
  }
  box.hidden = false;
  details.hidden = false;
  const fmt = (value) => (value === null || value === undefined ? "—" : `${Math.round(value)}`);
  box.textContent =
    `النبض الآن: ${fmt(chosen.actual_bpm)} | المتوقع له: ${fmt(chosen.expected_bpm)} | ${personStatus(chosen)}`;

  // The numbers behind the status, in the closed "تفاصيل القرار" section.
  const gap = chosen.gap_bpm === null ? "—" : `${chosen.gap_bpm >= 0 ? "+" : ""}${Math.round(chosen.gap_bpm)}`;
  const error = chosen.held_out_mae_bpm
    ? (chosen.uses === "personal" ? chosen.held_out_mae_bpm.personal : chosen.held_out_mae_bpm.general)
    : null;
  const lines = [
    `الشخص: ${chosen.id} (${chosen.uses === "personal" ? "نموذج شخصي" : "نموذج عام"})`,
    `الفرق الآن: ${gap} BPM`,
    `طبيعي: ضمن ±${chosen.close_bpm} من المتوقع`,
    `أعلى بكثير: +${chosen.gap_limit_bpm} أو أكثر فوق المتوقع`,
  ];
  if (error !== null) lines.push(`خطأ النموذج على بيانات لم يرها: ${error.toFixed(1)} BPM في المتوسط`);
  const list = document.getElementById("personDetailsList");
  list.replaceChildren(...lines.map((text) => {
    const item = document.createElement("li");
    item.textContent = text;
    return item;
  }));
}

// Display only: the same margins the detector uses (close_bpm, gap_limit_bpm), in words.
function personStatus(chosen) {
  const gap = chosen.gap_bpm;
  if (gap === null || gap === undefined) return "—";
  if (gap >= chosen.gap_limit_bpm) return "أعلى بكثير ⚠️";
  if (gap > chosen.close_bpm) return "أعلى بقليل";
  if (gap < -chosen.close_bpm) return "أقل من المتوقع";
  return "طبيعي ✅";
}

document.getElementById("personSelect").addEventListener("change", (event) => {
  postJson("/api/person", { person: event.target.value }).catch(showError);
});

// The contact's ntfy page, shown big at the top so a judge can open it on their phone first.
function renderNtfyPanel(snapshot) {
  const panel = document.getElementById("ntfyPanel");
  const url = snapshot.approval_url;
  panel.hidden = !url;
  if (!url) return;
  const link = document.getElementById("ntfyLink");
  if (link.href !== url) {
    link.href = url;
    link.textContent = url;
  }
}

document.getElementById("ntfyCopy").addEventListener("click", async () => {
  const button = document.getElementById("ntfyCopy");
  try {
    await navigator.clipboard.writeText(document.getElementById("ntfyLink").href);
    button.textContent = "تم النسخ ✓";
  } catch {
    button.textContent = "انسخه يدوياً";
  }
  setTimeout(() => { button.textContent = "نسخ الرابط"; }, 2000);
});

function renderContactPanel(snapshot) {
  const panel = document.getElementById("contactPanel");
  if (snapshot.phase !== "approval") {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  document.getElementById("contactPrompt").textContent = snapshot.prompt;
  const onPhone = snapshot.approval_channel === "phone";
  const note = document.getElementById("contactPhoneNote");
  document.getElementById("contactChoices").hidden = onPhone;
  note.hidden = !onPhone && !snapshot.approval_warning;
  note.replaceChildren();
  if (onPhone) {
    note.append("أُرسل طلب الموافقة إلى تلفون جهة الاتصال. تختار المستشفى من الإشعارات هنا: ");
    const link = document.createElement("a");
    link.href = snapshot.approval_url;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = snapshot.approval_url;
    note.append(link);
  } else {
    if (snapshot.approval_warning) note.textContent = snapshot.approval_warning;
    renderHospitals(snapshot.hospitals);
  }
}

/* ---------------- agent plan panel ---------------- */

const ACTION_NAMES = {
  ask_wearer: "سؤال مرتدي الساعة",
  find_hospitals: "البحث عن مستشفيات",
  retry_find_hospitals: "بحث ثانٍ عن مستشفيات",
  notify_contacts: "إبلاغ جهات الاتصال",
  request_approval: "طلب موافقة شخص",
  call_hospital: "الاتصال بالمستشفى",
  stop: "إنهاء الحالة",
};

let renderedAgentKey = "";

// Everything is written with textContent: text from the model is never treated as HTML.
const CONTEXT_STATES = {
  still: "ساكن",
  light_movement: "حركة خفيفة",
  exercise: "تمرين",
  recovery: "تعافٍ بعد التمرين",
};
const RECOVERY_NAMES = {
  not_in_recovery: "—",
  too_early: "مبكر للحكم",
  coming_down: "ينخفض كما يُتوقع",
  not_coming_down: "لا ينخفض كما يُتوقع",
};
const DOUBT_NAMES = { none: "لا شك", some: "بعض الشك", high: "شك كبير" };
const EXPLANATION_NAMES = {
  light_movement: "حركة خفيفة",
  signal_doubt: "شك في الإشارة",
  nothing: "لا شيء",
  worsening: "يزداد سوءاً",
  steady: "ثابت، لا يزداد",
};
const VERDICT_NAMES = { watch_quietly: "راقب بهدوء", check_now: "افحص الآن" };
const JUDGE_SOURCES = {
  llm: { label: "LLM", className: "agent-who-llm" },
  "code rule": { label: "قواعد الكود", className: "agent-who-rules" },
  fallback: { label: "بديل آمن", className: "agent-who-fixed" },
};
let renderedContextKey = "";

function renderContextPanel(context) {
  const panel = document.getElementById("contextPanel");
  const key = JSON.stringify(context || null);
  if (key === renderedContextKey) return;
  renderedContextKey = key;
  const quiet = (context && context.quiet_log) || [];
  if (!context || (!context.facts && !quiet.length)) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  const quietList = document.getElementById("quietLog");
  quietList.replaceChildren();
  (quiet.length ? quiet.slice(-5).reverse() : [{ note: "—" }]).forEach((entry) => {
    const item = document.createElement("li");
    item.dir = "auto";
    const time = entry.time ? new Date(entry.time).toLocaleTimeString() + " • " : "";
    const bpm = entry.hr_bpm === null || entry.hr_bpm === undefined ? "" : ` (${entry.hr_bpm} BPM)`;
    item.textContent = `${time}${entry.note}${bpm}`;
    quietList.appendChild(item);
  });
  document.getElementById("contextJudge").textContent =
    context.judge === "llm" ? "(نموذج لغوي محلي + قواعد الكود)" : "(قواعد الكود فقط)";
  const factList = document.getElementById("contextFacts");
  if (context.facts) fillFactList(factList, context.facts);
  else factList.replaceChildren();

  const box = document.getElementById("contextJudgement");
  box.replaceChildren();
  const judgement = context.judgement;
  if (!judgement) {
    box.textContent = "لا قرار بعد: يُسأل النموذج قبل فحص مرتديها بثوانٍ.";
    return;
  }
  const verdict = document.createElement("strong");
  verdict.textContent = VERDICT_NAMES[judgement.verdict] || judgement.verdict;
  const source = JUDGE_SOURCES[judgement.source] || JUDGE_SOURCES.fallback;
  const who = document.createElement("span");
  who.className = `agent-who ${source.className}`;
  who.textContent = source.label;
  const understood = document.createElement("div");
  understood.textContent = `الحالة كما فهمها: ${CONTEXT_STATES[judgement.state] || judgement.state}`;
  const explained = document.createElement("div");
  explained.textContent = `ما يفسّر القراءة: ${EXPLANATION_NAMES[judgement.explained_by] || "—"}`;
  const why = document.createElement("div");
  why.className = "agent-why";
  why.dir = "auto";
  why.textContent = judgement.reason;
  const usedLabel = document.createElement("div");
  usedLabel.className = "agent-label";
  usedLabel.textContent = "الحقائق التي بُني عليها هذا القرار:";
  const used = document.createElement("ul");
  used.className = "agent-plan context-facts";
  if (context.judgement_facts) fillFactList(used, context.judgement_facts);
  box.append(verdict, " ", who, understood, explained, why, usedLabel, used);
}

const SIDE_NAMES = { above: "فوق الحد الأعلى", below: "تحت الحد الأدنى", inside: "داخل الحدود" };

// One list of facts, as the code computed them (textContent only).
function fillFactList(list, facts) {
  const rows = [
    ["الحالة", CONTEXT_STATES[facts.state] || facts.state],
    ["النبض والحدود", (facts.hr_bpm === null ? "غير واضح" : `${Math.round(facts.hr_bpm)} BPM`) +
      ` • الحدود ${facts.limits[0]}–${facts.limits[1]} • ${SIDE_NAMES[facts.side] || facts.side}` +
      (facts.outside_by_bpm > 0 ? ` بـ ${Math.round(facts.outside_by_bpm)}` : "")],
    ["بعد التمرين", (RECOVERY_NAMES[facts.recovery] || facts.recovery) +
      (facts.recovery_drop_bpm !== null && facts.recovery !== "not_in_recovery"
        ? ` (انخفض ${Math.round(facts.recovery_drop_bpm)} BPM)` : "")],
    ["الارتفاع أثناء السكون", facts.rising_bpm_per_min === null
      ? "— (لا قراءات ساكنة كافية)" : `${Math.round(facts.rising_bpm_per_min)} BPM في الدقيقة`],
    ["الشك في الإشارة", `${DOUBT_NAMES[facts.signal_doubt] || facts.signal_doubt}` +
      ` (${Math.round(facts.unclear_share * 100)}% غير واضح)`],
    ["النوبات في آخر ساعة", String(facts.episodes_last_hour)],
    ...(facts.expected_bpm === undefined || facts.expected_bpm === null ? [] : [
      ["المتوقع لهذا الشخص", `${Math.round(facts.expected_bpm)} BPM` +
        (facts.gap_bpm === null ? "" : ` • الفرق ${facts.gap_bpm >= 0 ? "+" : ""}${Math.round(facts.gap_bpm)}`) +
        (facts.unexplained_gap ? " • فجوة كبيرة غير مفسَّرة" : "")],
    ]),
    ["مدة الخروج عن الحدود", `${Math.round(facts.seconds_outside || 0)} ثانية` +
      (facts.change_in_episode_bpm === null || facts.change_in_episode_bpm === undefined ? ""
        : ` • التغيّر منذ بدايتها ${Math.round(facts.change_in_episode_bpm)} BPM`)],
  ];
  list.replaceChildren();
  rows.forEach(([label, value]) => {
    const item = document.createElement("li");
    const name = document.createElement("span");
    name.className = "agent-label";
    name.textContent = `${label}: `;
    item.append(name, value);
    list.appendChild(item);
  });
}

const AGENT_SOURCES = {
  llm: { label: "LLM", className: "agent-who-llm" },
  fixed: { label: "الخطة الثابتة", className: "agent-who-fixed" },
  rules: { label: "قواعد الكود", className: "agent-who-rules" },
};

function renderAgentPanel(agent) {
  const panel = document.getElementById("agentPanel");
  const key = JSON.stringify(agent || null);
  if (key === renderedAgentKey) return;
  renderedAgentKey = key;
  if (!agent) {
    panel.hidden = true;
    return;
  }
  panel.hidden = false;
  document.getElementById("agentPlanner").textContent =
    agent.planner === "llm" ? "(نموذج لغوي محلي + قواعد الكود)" : "(الخطة الثابتة)";
  document.getElementById("agentGoal").textContent = agent.goal;

  const plan = document.getElementById("agentPlan");
  plan.replaceChildren();
  [...new Set(agent.proposed_plan || [])].forEach((action) => {
    const item = document.createElement("li");
    item.textContent = ACTION_NAMES[action] || action;
    plan.appendChild(item);
  });

  const decisions = document.getElementById("agentDecisions");
  decisions.replaceChildren();
  (agent.decisions || []).forEach((decision) => {
    const item = document.createElement("li");
    const action = document.createElement("strong");
    action.textContent = ACTION_NAMES[decision.action] || decision.action;
    const who = document.createElement("span");
    const source = AGENT_SOURCES[decision.source] || AGENT_SOURCES.fixed;
    who.className = `agent-who ${source.className}`;
    who.textContent = source.label;
    const why = document.createElement("span");
    why.className = "agent-why";
    why.dir = "auto";
    why.textContent = decision.reason;
    item.append(action, " ", who, " ", why);
    decisions.appendChild(item);
  });
}

function showError(error) {
  elements.backendStatus.textContent = `خطأ: ${error.message}`;
  elements.backendStatus.classList.add("error");
}

function clearError() {
  elements.backendStatus.classList.remove("error");
}

/* ---------------- realistic vitals generator ----------------
   Nothing here is a fixed number: each session picks its own resting heart rate,
   which then drifts slowly. Heart rate follows the scenario gradually (not instantly),
   with breathing and beat-to-beat variability. The backend estimates the displayed BPM
   from this signal, the same way it would from a real watch. */

const rand = (a, b) => a + Math.random() * (b - a);
const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());

class Vitals {
  constructor() {
    this.rest = rand(58, 80);
    this.defaultRest = this.rest; // Default: a random resting pulse, as before
    this.scenario = "rest";
    this.hr = this.rest;
    this.base = this.rest;
    this.tau = 20;
    this.wander = 0;
    this.hrv = 0;
    this.move = 0.012;
    this.moveTarget = 0.012;
    this.cad = rand(1.6, 2.1);
    this.ramp = 0; // BPM per minute added to the target (the "rising" scenario)
    this.rampTo = 0;
    this.loose = false; // loose strap: now and then the pulse is lost for 6-8 s
    this.slip = 0; // 2 s stretches left without a pulse
    this.respHz = rand(0.2, 0.3);
    this.cardiac = Math.random();
    this.resp = Math.random();
    this.t = 0;
    this.ppg = [];
    this.ax = [];
    this.ay = [];
    this.az = [];
    this.fill(8);
  }

  // With a selected person, "rest" is that person's own expected resting pulse.
  setRest(value) {
    if (Math.abs(this.rest - value) < 0.5) return;
    this.rest = value;
    if (this.scenario === "rest") this.base = value;
  }

  setScenario(name) {
    this.scenario = name;
    // a direct reading belongs to the judge's own low pulse only; any other case clears it
    this.direct = name === "custom" ? this.customDirect : null;
    this.ramp = 0;
    this.loose = false;
    if (name === "rest") {
      this.base = this.rest;
      this.moveTarget = 0.012;
      this.tau = 25;
    } else if (name === "exercise") {
      this.base = this.rest + rand(55, 95);
      this.moveTarget = rand(0.35, 0.8);
      this.tau = 12;
    } else if (name === "danger") {
      // 25 or more over the resting limit: a forced check, asked after 30 s
      this.base = rand(145, 172);
      this.moveTarget = 0.012;
      this.tau = 6;
    } else if (name === "hardExercise") {
      // a real workout, used before the recovery scenarios
      this.base = rand(145, 160);
      this.moveTarget = rand(0.4, 0.7);
      this.tau = 8;
    } else if (name === "stuck") {
      // exercise stops, but the pulse stays where it was
      this.base = Math.max(this.hr, rand(142, 150));
      this.moveTarget = 0.012;
      this.tau = 30;
    } else if (name === "mild") {
      // a little over the resting limit, still wrist
      this.base = rand(127, 133);
      this.moveTarget = 0.012;
      this.tau = 3;
    } else if (name === "light") {
      // a little over the resting limit while pottering about (under the 0.10 g "moving" line)
      this.base = rand(127, 133);
      this.moveTarget = rand(0.07, 0.1);
      this.tau = 3;
    } else if (name === "lightSettle") {
      // still pottering about, and the pulse settles back near rest
      this.base = this.rest + rand(10, 20);
      this.moveTarget = rand(0.07, 0.1);
      this.tau = 8;
    } else if (name === "rising") {
      // still wrist, pulse climbing steadily from about 100 BPM
      this.base = Math.max(this.hr, rand(100, 105));
      this.ramp = rand(18, 25);
      this.rampTo = 165;
      this.moveTarget = 0.012;
      this.tau = 3;
    } else if (name === "creeping") {
      // still wrist, a little over the limit and slowly getting worse (below the forced 10/min)
      this.base = Math.max(this.hr, rand(121, 123));
      this.ramp = rand(6, 8);
      this.rampTo = 137;
      this.moveTarget = 0.012;
      this.tau = 3;
    } else if (name === "aboveExpected") {
      // still wrist, inside the 40-120 limits, but far above a typical resting pulse
      this.base = rand(102, 110);
      this.moveTarget = 0.012;
      this.tau = 6;
    } else if (name === "loose") {
      this.base = rand(127, 133);
      this.moveTarget = 0.012;
      this.tau = 3;
      this.loose = true;
    } else if (name === "custom") {
      // the judge's own case: their pulse and movement (set by setCustom)
      this.base = this.customBpm;
      this.moveTarget = this.customMove;
      this.tau = 4;
    }
  }

  setCustom(bpm, move, direct = null) {
    this.customBpm = bpm;
    this.customMove = move;
    this.customDirect = direct; // a number: sent as the watch's own reading, not read from the wave
  }

  tick(dt) {
    if (this.ramp) this.base = Math.min(this.rampTo, this.base + (this.ramp * dt) / 60);
    this.wander += (-this.wander / 60) * dt + gauss() * 0.35 * Math.sqrt(dt);
    this.hrv += (-this.hrv / 4) * dt + gauss() * 0.9 * Math.sqrt(dt);
    this.hr += ((this.base + this.wander - this.hr) * dt) / this.tau;
    this.move += ((this.moveTarget - this.move) * dt) / 4;
    this.resp += this.respHz * dt;
    const rsa = 2 * Math.sin(2 * Math.PI * this.resp) * (1 - Math.min(1, this.move * 1.5));
    this.cardiac = (this.cardiac + (Math.max(25, this.hr + this.hrv + rsa) / 60) * dt) % 1;
  }

  fill(seconds) {
    const samples = Math.round(seconds * 64);
    if (this.loose && this.slip === 0 && Math.random() < 0.2) this.slip = Math.random() < 0.5 ? 3 : 4;
    const noPulse = this.slip > 0; // the strap slipped: no pulse in these seconds
    if (this.slip > 0) this.slip -= 1;
    for (let i = 0; i < samples; i += 1) {
      this.tick(1 / 64);
      const phase = this.cardiac * 2 * Math.PI;
      const step = Math.sin(2 * Math.PI * this.cad * this.t);
      this.ppg.push(
        noPulse
          ? gauss() * 0.8
          : Math.sin(phase) + 0.25 * Math.sin(2 * phase + 0.8) +
            0.2 * this.move * step +
            0.2 * Math.sin(2 * Math.PI * 0.2 * this.t) +
            gauss() * 0.04,
      );
      if (i % 2 === 0) {
        this.ax.push(this.move * step + gauss() * 0.008);
        this.ay.push(0.5 * this.move * step + gauss() * 0.008);
        this.az.push(1 + this.move * step + gauss() * 0.008);
      }
      this.t += 1 / 64;
    }
    this.ppg = this.ppg.slice(-512);
    this.ax = this.ax.slice(-256);
    this.ay = this.ay.slice(-256);
    this.az = this.az.slice(-256);
  }
}

const vitals = new Vitals();

function makeSensorWindow() {
  return {
    source: "synthetic",
    timestamp: new Date(Date.now() - 8000).toISOString(),
    ppg: vitals.ppg.slice(),
    acc_x: vitals.ax.slice(),
    acc_y: vitals.ay.slice(),
    acc_z: vitals.az.slice(),
    location: state.geolocationActive ? state.location : null,
    ...(vitals.direct ? { direct_bpm: vitals.direct } : {}),
  };
}

async function sendSensorWindow() {
  if (state.sending) return;
  state.sending = true;
  try {
    clearError();
    await postJson("/api/window", makeSensorWindow());
  } catch (error) {
    showError(error);
  } finally {
    state.sending = false;
  }
}

function stopStream() {
  if (state.streamTimer !== null) {
    clearInterval(state.streamTimer);
    state.streamTimer = null;
  }
}

function startStream() {
  if (state.streamTimer !== null) return;
  const tick = () => {
    vitals.fill(2);
    sendSensorWindow();
  };
  tick();
  state.streamTimer = setInterval(tick, 2000);
}

async function setScenario(name, keepSequence = false) {
  if (!keepSequence) stopSequence();
  try {
    const phase = state.snapshot && state.snapshot.phase;
    if (phase === "complete" || phase === "error") await postJson("/api/clear-case", {});
    vitals.setScenario(name);
    startStream();
  } catch (error) {
    showError(error);
  }
}

/* Scenarios for the facts the LLM reads: each is a list of [vitals scenario, seconds] steps;
   the last step lasts until another button is pressed. */
const CONTEXT_SCENARIOS = {
  ctxLight: [["light", 0]],
  // over the limit for about 35-40 s, then back: inside the 2-minute silent watch, so the
  // wearer is never asked (the code rules still apply)
  ctxSettle: [["light", 40], ["lightSettle", 0]],
  ctxRecoveryOk: [["hardExercise", 60], ["rest", 0]],
  ctxRecoveryStuck: [["hardExercise", 60], ["stuck", 0]],
  ctxRising: [["rest", 6], ["rising", 0]],
  ctxCreeping: [["creeping", 0]],
  ctxAboveExpected: [["rest", 20], ["aboveExpected", 0]],
  ctxLoose: [["loose", 0]],
  ctxRepeated: [["mild", 14], ["rest", 26], ["mild", 14], ["rest", 26], ["mild", 14], ["rest", 26], ["mild", 0]],
};
let sequenceTimers = [];

function stopSequence() {
  sequenceTimers.forEach(clearTimeout);
  sequenceTimers = [];
}

async function playSequence(steps) {
  stopSequence();
  let at = 0;
  steps.forEach(([name, seconds], index) => {
    if (index === 0) setScenario(name, true);
    else sequenceTimers.push(setTimeout(() => setScenario(name, true), at * 1000));
    at += seconds;
  });
}

function resetAll() {
  stopSequence();
  postJson("/api/reset", {})
    .then(() => { vitals.setScenario("rest"); startStream(); })
    .catch(showError);
}

// Close a finished case but keep the mode and any calibrated profile.
function closeCase() {
  stopSequence();
  postJson("/api/clear-case", {})
    .then(() => { vitals.setScenario("rest"); startStream(); })
    .catch(showError);
}

function answerWearer(payload, nextView) {
  state.answered = true; // switch screens right away, don't wait for the server
  if (nextView === "processing") showProcessing();
  else showView(nextView);
  postJson("/api/wearer-response", payload).catch((error) => {
    state.answered = false;
    showError(error);
  });
}

/* ---------------- polling ---------------- */

async function pollState() {
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    if (!response.ok) throw new Error(`تعذر قراءة حالة الوكيل (${response.status})`);
    const snapshot = await response.json();
    clearError();
    applySnapshot(snapshot);
  } catch (error) {
    showError(error);
  }
}

async function pollLoop() {
  await pollState();
  const busy = state.snapshot &&
    ["wearer_check", "approval", "processing"].includes(state.snapshot.phase);
  setTimeout(pollLoop, busy ? 300 : 1200);
}

/* ---------------- buttons ---------------- */

// Display only: mark the last scenario button pressed until another scenario or reset.
const SCENARIO_BUTTONS = ["simNormalBtn", "simExerciseBtn", "simDangerBtn", ...Object.keys(CONTEXT_SCENARIOS)];

function markScenario(id) {
  SCENARIO_BUTTONS.forEach((buttonId) => {
    const button = document.getElementById(buttonId);
    const selected = buttonId === id;
    button.classList.toggle("selected", selected);
    button.setAttribute("aria-pressed", selected ? "true" : "false");
  });
}

document.getElementById("btnTriggerAlert").addEventListener("click", () => {
  markScenario("simDangerBtn");
  setScenario("danger");
});
document.getElementById("sideBtn").addEventListener("click", () => {
  markScenario("simDangerBtn");
  setScenario("danger");
});
document.getElementById("simNormalBtn").addEventListener("click", () => {
  markScenario("simNormalBtn");
  setScenario("rest");
});
document.getElementById("simExerciseBtn").addEventListener("click", () => {
  markScenario("simExerciseBtn");
  setScenario("exercise");
});
document.getElementById("simDangerBtn").addEventListener("click", () => {
  markScenario("simDangerBtn");
  setScenario("danger");
});
Object.entries(CONTEXT_SCENARIOS).forEach(([id, steps]) =>
  document.getElementById(id).addEventListener("click", () => {
    markScenario(id);
    playSequence(steps);
  }));
["crownBtn", "simResetBtn"].forEach((id) =>
  document.getElementById(id).addEventListener("click", () => {
    markScenario(null);
    resetAll();
  }));
document.getElementById("btnEndCall").addEventListener("click", closeCase);

document.getElementById("btnOpenProfile").addEventListener("click", () => showView("profile"));
document.getElementById("btnBackHome").addEventListener("click", () => showView("home"));

document.getElementById("btnImOk").addEventListener("click", () =>
  answerWearer({ kind: "dismiss", reason: "fine" }, "home"));
document.getElementById("btnCancelExercise").addEventListener("click", () =>
  answerWearer({ kind: "dismiss", reason: "exercise" }, "home"));
document.getElementById("btnCancelFalse").addEventListener("click", () =>
  answerWearer({ kind: "dismiss", reason: "false_reading" }, "home"));
document.getElementById("btnNeedHelp").addEventListener("click", () =>
  answerWearer({ kind: "need_help" }, "processing"));

document.getElementById("btnRefuseCall").addEventListener("click", () => {
  postJson("/api/hospital-approval", { approved: false }).catch(showError);
});

document.getElementById("modeNormalBtn").addEventListener("click", () => {
  postJson("/api/mode", { mode: "normal" }).catch(showError);
});
document.getElementById("modePatientBtn").addEventListener("click", () => {
  postJson("/api/mode", { mode: "patient" }).catch(showError);
});

/* ---------------- the judge's own case ---------------- */

const DIRECT_LABEL = "قراءة مباشرة: لم تُقرأ من موجة الإشارة";
const MOVE_NAMES = { "0.012": "ساكن", "0.08": "حركة خفيفة", "0.3": "مشي", "0.6": "تمرين" };
document.getElementById("customStart").addEventListener("click", () => {
  const out = document.getElementById("customResult");
  const bpm = Number(document.getElementById("customBpm").value);
  const moveText = document.getElementById("customMove").value;
  // The signal reading is correct (measured, see the README "What the watch reads") from 50 BPM
  // still and from 100 BPM with walking or exercise. Below that, down to 30, the typed number is
  // sent as a direct reading (as a real watch would send its number), not read from the wave.
  const moving = Number(moveText) >= 0.1;
  const signalLowest = moving ? 100 : 50;
  if (!Number.isFinite(bpm) || bpm < 30 || bpm > 220) {
    out.className = "jury-result high";
    out.textContent = "أدخل نبضاً بين 30 و220";
    return;
  }
  const direct = bpm < signalLowest ? bpm : null;
  markScenario(null);
  stopSequence();
  vitals.setCustom(bpm, Number(moveText), direct);
  setScenario("custom");
  out.className = "jury-result";
  out.textContent = `بدأت حالتك: ${bpm} BPM، ${MOVE_NAMES[moveText]}.` +
    (direct ? ` ${DIRECT_LABEL}.` : "") + " تابع الساعة وتفاصيل القرار.";
});

/* ---------------- jury panel ---------------- */

const juryUser = document.getElementById("juryUser");
juryUser.addEventListener("change", () => {
  document.getElementById("juryBaselineBox").hidden = juryUser.value !== "patient";
});
document.getElementById("juryRun").addEventListener("click", async () => {
  const out = document.getElementById("juryResult");
  try {
    const response = await fetch("/api/assess", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_type: juryUser.value,
        bpm: Number(document.getElementById("juryBpm").value),
        baseline: Number(document.getElementById("juryBaseline").value),
      }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    const names = { high: "مرتفع", low: "منخفض", normal: "طبيعي" };
    out.className = `jury-result ${result.verdict}`;
    out.textContent =
      `${juryUser.selectedOptions[0].text} • ${result.bpm} BPM ← ${names[result.verdict]} ` +
      `(النطاق الآمن لهذا المستخدم أثناء الراحة: ${result.range[0]}–${result.range[1]})`;
  } catch (error) {
    out.className = "jury-result high";
    out.textContent = error.message;
  }
});

/* ---------------- PPG wave on the watch face ---------------- */

const canvas = document.getElementById("ppgCanvas");
const ctx = canvas.getContext("2d");

function drawPpgWave() {
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  ctx.strokeStyle = state.hr > 125 && !state.moving ? "#f87171" : "#38bdf8";
  ctx.lineWidth = 2;
  ctx.beginPath();
  state.wavePhase += (state.hr / 60) * 0.14;
  for (let x = 0; x < width; x += 1) {
    const t = x * 0.08 - state.wavePhase;
    const beat = Math.sin(t) + 0.45 * Math.sin(2 * t);
    const y = height / 2 - beat * 11;
    if (x === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  }
  ctx.stroke();
  requestAnimationFrame(drawPpgWave);
}

/* ---------------- consent to share the location with the contact ---------------- */

// The server keeps the choice (a local file, the choice only). The box under the scenario
// buttons follows it; it is the only place to turn sharing on or off.
const shareLocationBox = document.getElementById("shareLocation");
shareLocationBox.checked = false;
state.consentKnown = false;

function sendShareLocation(share) {
  shareLocationBox.checked = share;
  return postJson("/api/share-location", { share }).catch(showError);
}

function renderConsent(snapshot) {
  if (typeof snapshot.share_location !== "boolean") return;
  if (!state.consentChanging) shareLocationBox.checked = snapshot.share_location;
  state.consentKnown = true;
}

shareLocationBox.addEventListener("change", async () => {
  // turning it on asks the browser for the location permission (if it has not yet)
  if (shareLocationBox.checked) startGeolocation();
  state.consentChanging = true;
  await sendShareLocation(shareLocationBox.checked);
  state.consentChanging = false;
});

/* ---------------- event log (display only) ---------------- */

const HISTORY_NAMES = {
  alert: "تنبيه",
  wearer_question: "سؤال الاطمئنان",
  wearer_answer: "جواب مرتدي الساعة",
  approval: "الموافقة",
  recovery: "تعافٍ",
  case_end: "نهاية الحالة",
};
const historyPanel = document.getElementById("historyPanel");

function renderHistory(data) {
  const list = document.getElementById("historyList");
  const summary = document.getElementById("historySummary");
  list.replaceChildren();
  if (!data.enabled) {
    summary.textContent = "السجل غير مفعّل في هذا التشغيل.";
    return;
  }
  const last = data.last_reading;
  summary.textContent =
    `قراءات النبض المحفوظة: ${data.readings}` +
    (last && last.hr_bpm !== null ? ` • آخرها ${Math.round(last.hr_bpm)} BPM` : "") +
    (data.error ? ` • ${data.error}` : "");
  // Identical events in a row (same kind and text, as older logs may hold) show as one line with
  // a count; the newest one gives the time and pulse.
  const groups = [];
  for (const event of data.events) {
    const last = groups[groups.length - 1];
    if (last && last.event.kind === event.kind && last.event.detail === event.detail) last.count += 1;
    else groups.push({ event, count: 1 });
  }
  for (const { event, count } of groups) {
    const item = document.createElement("li");
    const time = new Date(event.time).toLocaleTimeString();
    const hr = event.hr_bpm === null ? "" : ` (${Math.round(event.hr_bpm)} BPM)`;
    const times = count > 1 ? ` ×${count}` : "";
    item.textContent = `${time} • ${HISTORY_NAMES[event.kind] || event.kind}${hr}: ${event.detail}${times}`;
    list.append(item);
  }
  if (!data.events.length) {
    const item = document.createElement("li");
    item.textContent = "لا أحداث بعد.";
    list.append(item);
  }
}

async function loadHistory() {
  try {
    const response = await fetch("/api/history", { cache: "no-store" });
    if (response.ok) renderHistory(await response.json());
  } catch {
    // display only: a failed refresh changes nothing else
  }
}

historyPanel.addEventListener("toggle", () => {
  if (historyPanel.open) loadHistory();
});
setInterval(() => {
  if (historyPanel.open) loadHistory();
}, 5000);
document.getElementById("historyClear").addEventListener("click", async () => {
  try {
    // not postJson: this answer is the log, not the watch state
    const response = await fetch("/api/history/clear", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: "{}",
    });
    if (response.ok) renderHistory(await response.json());
  } catch {
    // display only
  }
});

/* ---------------- start ---------------- */

updateClock();
setInterval(updateClock, 1000);
setInterval(() => {
  if (state.deadlineAt !== null) {
    elements.countdownNum.textContent =
      Math.max(0, Math.ceil((state.deadlineAt - performance.now()) / 1000));
  }
}, 200);
pollLoop();
startGeolocation();
startStream();
drawPpgWave();
