import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";
import vm from "node:vm";

const html = await readFile(new URL("../drive_reports.html", import.meta.url), "utf8");
const scriptMatch = html.match(/<script>\s*([\s\S]*?)\s*<\/script>/);
assert.ok(scriptMatch, "drive_reports.html missing inline script");

function makeNode(tag, attrs = {}) {
  const listeners = new Map();
  const classes = new Set();
  const children = [];
  let _innerHTML = "";
  let _textContent = "";

  const node = {
    tagName: String(tag).toUpperCase(),
    attributes: { ...attrs },
    dataset: {},
    style: {},
    children,
    hidden: false,
    disabled: false,
    tabIndex: -1,
    scrollTop: 0,
    classList: {
      add(...names) { names.forEach((n) => classes.add(n)); },
      remove(...names) { names.forEach((n) => classes.delete(n)); },
      toggle(name, force) {
        if (force === undefined) {
          if (classes.has(name)) { classes.delete(name); return false; }
          classes.add(name); return true;
        }
        if (force) classes.add(name); else classes.delete(name);
        return Boolean(force);
      },
      contains(name) { return classes.has(name); },
    },
    set className(val) {
      classes.clear();
      String(val || "").split(/\s+/).filter(Boolean).forEach((n) => classes.add(n));
    },
    get className() { return Array.from(classes).join(" "); },
    set innerHTML(val) {
      _innerHTML = String(val || "");
      if (_innerHTML === "") children.length = 0;
    },
    get innerHTML() { return _innerHTML; },
    set textContent(val) { _textContent = String(val ?? ""); },
    get textContent() {
      if (children.length) return children.map((c) => c.textContent).join(" ") || _textContent;
      return _textContent;
    },
    setAttribute(k, v) {
      this.attributes[k] = String(v);
      if (k.startsWith("data-")) {
        this.dataset[k.slice(5)] = String(v);
      }
    },
    getAttribute(k) { return this.attributes[k] ?? null; },
    appendChild(child) {
      if (child && child.tagName === "#fragment") {
        for (const c of child.children) children.push(c);
      } else {
        children.push(child);
      }
      return child;
    },
    append(...nodes) {
      for (const n of nodes) this.appendChild(n);
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatchEvent(event) {
      const ev = {
        target: node,
        currentTarget: node,
        defaultPrevented: false,
        stopped: false,
        preventDefault() { this.defaultPrevented = true; },
        stopPropagation() { this.stopped = true; },
        ...event,
      };
      for (const fn of listeners.get(ev.type) || []) {
        fn(ev);
      }
      return ev;
    },
    closest(selector) {
      const parts = selector.split(",").map((s) => s.trim().toUpperCase());
      return parts.includes(node.tagName) ? node : null;
    },
    focus() { node._focused = true; },
  };
  return node;
}

function createHarness() {
  const byId = new Map();
  const ids = [
    "statusBanner",
    "reportCount",
    "reportsContainer",
    "reportModalBackdrop",
    "reportModal",
    "modalTripMeta",
    "modalVehicleName",
    "modalTripSummary",
    "modalScoreRing",
    "modalScoreValue",
    "modalScoreGrade",
    "modalScoreHb",
    "modalPageTitle",
    "modalTimeRange",
    "modalBody",
    "btnModalClose",
    "btnRefreshReports",
    "modelHealthSection",
    "modelHealthTitle",
    "modelHealthSubtitle",
    "modelHealthBadge",
    "modelHealthBarFill",
    "modelHealthMetrics",
    "modelHealthSummary",
    "modelHealthMeta",
  ];
  for (const id of ids) byId.set(id, makeNode("div", { id }));
  byId.get("reportModalBackdrop").hidden = true;

  const tabs = [0, 1, 2, 3, 4].map((i) => {
    const t = makeNode("button", { class: "modal-tab" });
    t.dataset.tab = String(i);
    return t;
  });

  const docListeners = new Map();
  const document = {
    body: makeNode("body"),
    activeElement: null,
    getElementById(id) { return byId.get(id) || makeNode("div", { id }); },
    querySelectorAll(sel) {
      if (sel === ".modal-tab") return tabs;
      return [];
    },
    createElement(tag) { return makeNode(tag); },
    createDocumentFragment() { return makeNode("#fragment"); },
    addEventListener(type, fn) {
      if (!docListeners.has(type)) docListeners.set(type, []);
      docListeners.get(type).push(fn);
    },
    dispatchDocEvent(ev) {
      for (const fn of docListeners.get(ev.type) || []) fn(ev);
    },
  };

  const ctx = vm.createContext({
    document,
    fetch: async () => ({ ok: true, json: async () => ({ ok: true, reports: [] }) }),
    console,
    Math,
    Number,
    String,
    Array,
    Boolean,
  });
  vm.runInContext(scriptMatch[1], ctx);
  return { ctx, byId, tabs, document };
}

test("grade tone and color mapping distinguish Grade A/S (green), B (yellow), and C (red)", () => {
  const { ctx } = createHarness();
  assert.equal(ctx.getGradeTone({ grade: "S", score: 95 }), "grade-a");
  assert.equal(ctx.getGradeTone({ grade: "A", score: 85 }), "grade-a");
  assert.equal(ctx.getGradeTone({ grade: "B", score: 75 }), "grade-b");
  assert.equal(ctx.getGradeTone({ grade: "C", score: 63 }), "grade-c");
  assert.equal(ctx.getGradeTone({ grade: "", score: 82 }), "grade-a");
  assert.equal(ctx.getGradeTone({ grade: "", score: 70 }), "grade-b");
  assert.equal(ctx.getGradeTone({ grade: "", score: 69 }), "grade-c");

  assert.equal(ctx.getGradeColor("grade-a"), "#22c55e");
  assert.equal(ctx.getGradeColor("grade-b"), "#facc15");
  assert.equal(ctx.getGradeColor("grade-c"), "#ef4444");

  assert.equal(ctx.getScoreBarColor(90), "#22c55e");
  assert.equal(ctx.getScoreBarColor(75), "#facc15");
  assert.equal(ctx.getScoreBarColor(60), "#ef4444");
});

test("clicking report card opens 3-tab detail modal while delete button stays isolated", () => {
  const { ctx, byId, tabs } = createHarness();
  const reports = [
    {
      report_id: "20261201_080000",
      time_range_label: "2026-12-01 07:30 ~ 08:00",
      vehicle_name: "GENESIS G80",
      distance_km: 15.0,
      duration_s: 1801,
      duration_text: "30분 01초",
      moving_s: 1476,
      moving_text: "24분 36초",
      idle_s: 325,
      idle_text: "5분 25초",
      score: 63,
      grade: "C",
      deductions: [{ reason: "자동주행 급정거 4회", points: -24 }],
      ratios: { auto_pct: 79, steer_pct: 5, pedal_pct: 16 },
      controls: {
        auto: { seconds: 1155, count: 83, text: "19분 15초 (83회)" },
        steer: { seconds: 138, count: 71, text: "2분 18초 (71회)" },
        gas: { seconds: 190, count: 59, text: "3분 10초 (59회)" },
        brake: { seconds: 49, count: 22, text: "49초 (22회)" },
      },
      speed: {
        avg_kph: 36.6,
        max_kph: 128.3,
        long_score: 78,
        lat_score: 86,
        long_jerk_rms: 0.42,
        lat_accel_peak: 1.15,
      },
      hard_brakes: {
        total_count: 4,
        auto_count: 4,
        manual_count: 0,
        auto_peak_decel: -3.21,
        manual_peak_decel: 0.0,
        events: [
          {
            time_str: "07:45",
            source: "auto",
            source_label: "자동주행",
            start_speed_kph: 62,
            end_speed_kph: 28,
            peak_decel: -3.21,
          },
        ],
      },
      file_path: "/data/drive_reports/20261201_080000.json",
    },
    {
      report_id: "20261201_070000",
      score: 76,
      grade: "B",
    },
    {
      report_id: "20261201_060000",
      score: 91,
      grade: "A",
    },
  ];

  ctx.renderReports(reports);
  const cards = byId.get("reportsContainer").children;
  assert.equal(cards.length, 3);
  assert.ok(cards[0].children[0].children[1].classList.contains("pill--grade-c"));
  assert.ok(cards[1].children[0].children[1].classList.contains("pill--grade-b"));
  assert.ok(cards[2].children[0].children[1].classList.contains("pill--grade-a"));

  // Delete button click must call stopPropagation and must not open modal.
  const footer = cards[0].children[5];
  const delBtn = footer.children[1].children[1];
  const delEv = delBtn.dispatchEvent({ type: "click", target: delBtn });
  assert.equal(delEv.stopped, true);
  assert.equal(byId.get("reportModalBackdrop").hidden, true);

  // Clicking the card opens Tab 0.
  cards[0].dispatchEvent({ type: "click", target: cards[0] });
  assert.equal(byId.get("reportModalBackdrop").hidden, false);
  assert.equal(byId.get("modalPageTitle").textContent, "1. 자동주행 vs 수동 제어 비율");
  assert.equal(byId.get("modalScoreValue").textContent, "63");
  assert.equal(byId.get("modalScoreGrade").textContent, "Grade C");
  assert.equal(byId.get("modalScoreGrade").style.color, "#ef4444");
  assert.match(byId.get("modalBody").textContent, /19분 15초 \(83회\)/);

  // Switch to Tab 1 (speed & smoothness) via left-rail tab.
  tabs[1].dispatchEvent({ type: "click" });
  assert.equal(byId.get("modalPageTitle").textContent, "2. 주행 속도 및 승차감 품질");
  assert.match(byId.get("modalBody").textContent, /자동주행 급정거 4회/);
  assert.match(byId.get("modalBody").textContent, /종방향 저크 RMS 0\.42/);

  // Switch to Tab 2 (hard brakes & storage) via left-rail tab.
  tabs[2].dispatchEvent({ type: "click" });
  assert.equal(byId.get("modalPageTitle").textContent, "3. 급정거 분석 · 로컬 저장");
  assert.match(byId.get("modalBody").textContent, /-3\.21 m\/s²/);
  assert.match(byId.get("modalBody").textContent, /\/data\/drive_reports\/20261201_080000\.json/);

  // Close modal via top-right close button.
  byId.get("btnModalClose").dispatchEvent({ type: "click" });
  assert.equal(byId.get("reportModalBackdrop").hidden, true);
});

test("model health card renders live Scarab check and Tab 4 displays embedded health", () => {
  const { ctx, byId, tabs } = createHarness();
  ctx.renderModelHealth({
    status: "PASS",
    status_label: "정상 (PASS)",
    summary_ko: "Scarab 정상 동작 · 평균 32.1ms / 최대 38.4ms · 50ms 초과 0회",
    frames_total: 240,
    frames_parked: 40,
    frames_moving: 200,
    exec_ms_mean: 32.1,
    exec_ms_p95: 34.5,
    exec_ms_max: 38.4,
    over_50ms_count: 0,
    odom_valid_pct: 100.0,
    pose_valid_pct: 99.5,
    non_finite_count: 0,
    frame_drop_perc_max: 0.0,
    updated_text: "2026-12-16 12:15:00",
    runtime: {
      model_name: "Scarab",
      backend: "QCOM",
      checkpoint_short: "22843c35…/1",
      camera_label: "1928x1208",
      worker_affinity: [7],
      worker_priority: 54,
    },
  });
  assert.equal(byId.get("modelHealthTitle").textContent, "주행 모델 자동 점검 (Scarab · QCOM)");
  assert.equal(byId.get("modelHealthBadge").textContent, "정상 (PASS)");
  assert.ok(byId.get("modelHealthBadge").classList.contains("pill--grade-a"));
  assert.match(byId.get("modelHealthMetrics").textContent, /32\.1 \/ 34\.5 ms/);

  ctx.openReportModal({
    report_id: "20261216_121500",
    score: 94,
    grade: "S",
    model_health: {
      status: "PASS",
      status_label: "정상 (PASS)",
      summary_ko: "Scarab 정상 동작",
      frames_total: 120,
      exec_ms_mean: 31.8,
      exec_ms_p95: 34.0,
      exec_ms_max: 37.2,
      over_50ms_count: 0,
      odom_valid_pct: 100.0,
      pose_valid_pct: 100.0,
      non_finite_count: 0,
      runtime: { model_name: "Scarab", backend: "QCOM", checkpoint_short: "22843c35…/1", camera_label: "1928x1208" },
    },
  }, 3);
  assert.equal(byId.get("modalPageTitle").textContent, "4. 주행 모델 자동 점검 (Scarab)");
  assert.match(byId.get("modalBody").textContent, /31\.8 \/ 34\.0 ms/);
  assert.equal(tabs[3].classList.contains("is-active"), true);
});

test("Tab 5 renders control precision metrics and empty state fallback", () => {
  const { ctx, byId, tabs } = createHarness();
  ctx.openReportModal({
    report_id: "20261220_090000",
    score: 88,
    grade: "A",
    control_precision: {
      has_data: true,
      longitudinal: {
        accel_track_err_rms: 0.31,
        decel_track_err_rms: 0.24,
        act_track_err_rms: 0.19,
        two_stage_stop_count: 2,
        departure_delay_avg_s: 0.52,
        departure_count: 4,
      },
      lead_follow: {
        follow_time_s: 320.5,
        follow_ratio_pct: 61.2,
        v_rel_rms: 0.85,
        decel_reaction_avg_s: 0.74,
        decel_event_count: 6,
        accel_reaction_avg_s: 0.48,
        accel_event_count: 5,
      },
      lateral: {
        lat_err_rms: 0.18,
        curve_lat_err_rms: 0.33,
        saturation_pct: 9.4,
        oscillation_count: 2,
        angle_offset_avg_deg: 0.42,
        active_time_s: 410.0,
      },
    },
  }, 4);
  assert.equal(byId.get("modalPageTitle").textContent, "5. 제어 정밀도 분석 (종·추종·횡)");
  assert.equal(tabs[4].classList.contains("is-active"), true);
  const body = byId.get("modalBody").textContent;
  assert.match(body, /가감속 응답 · 정차 품질/);
  assert.match(body, /2단 정지 2회/);
  assert.match(body, /감속 0\.74s \(6회\)/);
  assert.match(body, /코너 0\.33/);
  assert.match(body, /토크 포화 9\.4%/);

  ctx.openReportModal({ report_id: "legacy", score: 80, grade: "B" }, 4);
  assert.match(byId.get("modalBody").textContent, /제어 정밀도 분석 데이터가 아직 없습니다/);
});

test("modal uses top-anchored fixed-height layout without footer navigation buttons", () => {
  assert.ok(!html.includes("btnModalPrev"));
  assert.ok(!html.includes("btnModalNext"));
  assert.ok(!html.includes("btnModalDone"));
  assert.match(html, /align-items:\s*flex-start;/);
  assert.ok(html.includes("height: min(calc(100dvh - 40px), 680px);"));
});
