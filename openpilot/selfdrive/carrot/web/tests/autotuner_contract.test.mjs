import test from "node:test";
import assert from "node:assert/strict";

import { AI_PROVIDERS, buildComprehensiveEvaluation, buildSystemPrompt, buildUserPrompt, callAiTuner, getActiveLanguage, loadAiConfig, saveAiConfig } from "../src/features/logs/autotuner/ai_client.js";
import { getInitialLayoutMode } from "../src/features/logs/autotuner/controller.js";
import { PRESET_ISSUES, renderAutoTunerHtml, renderPlaceholderHtml, renderResultsHtml, renderRollbackModalHtml } from "../src/features/logs/autotuner/view.js";

test("AI_PROVIDERS contains Free default mode, Gemini, OpenAI, Claude, Grok, and Custom", () => {
  assert.ok(AI_PROVIDERS.free);
  assert.ok(AI_PROVIDERS.free.isFree);
  assert.ok(AI_PROVIDERS.gemini);
  assert.ok(AI_PROVIDERS.openai);
  assert.ok(AI_PROVIDERS.claude);
  assert.ok(AI_PROVIDERS.grok);
  assert.ok(AI_PROVIDERS.custom);

  const defaultConfig = loadAiConfig();
  assert.equal(defaultConfig.provider, "free");
});

test("Default Free mode callAiTuner executes without API key and returns structured result", async () => {
  const telemetryData = {
    route: "000000a0--0d93fa7497",
    segmentCount: 3,
    stats: {
      maxTargetAccel: 1.95,
      minAccel: -1.2,
      avgSpeed: 45.0,
    },
    episodes: [
      { type: "harsh_catchup_accel", t: 1.5, aTarget: 1.95, aCmd: 2.1 },
    ],
    currentParams: {
      CruiseMaxVals1: "200",
      DynamicTFollow: "30",
    },
  };

  const freeResult = await callAiTuner(telemetryData, "선행차 캐치업 급가속", { provider: "free" });
  assert.ok(freeResult.isFreeMode);
  assert.ok(freeResult.summary);
  assert.ok(freeResult.rootCause);
  assert.ok(Array.isArray(freeResult.recommendedParams));
  assert.ok(freeResult.recommendedParams.length > 0);

  const paramNames = freeResult.recommendedParams.map((p) => p.name);
  assert.ok(paramNames.includes("CruiseMaxVals1"));
});

test("PRESET_ISSUES covers requested presets", () => {
  assert.ok(PRESET_ISSUES.length >= 6);
  const labels = PRESET_ISSUES.map((p) => p.label).join(" ");
  assert.match(labels, /종합 주행 상태 분석/);
  assert.match(labels, /선행차 캐치업 급가속/);
  assert.match(labels, /선행차 출발시 가속 느림/);
  assert.match(labels, /정지차 인식 급브레이크/);
  assert.match(labels, /직선로 쏠림/);
  assert.match(labels, /곡선로 쏠림/);
});

test("renderAutoTunerHtml renders tabs, mode switcher, and responsive 2-column layout", () => {
  const landscapeHtml = renderAutoTunerHtml({
    route: "000000a0--0d93fa7497",
    segmentCount: 5,
    isAllSegments: true,
    aiConfig: { provider: "free", model: "built-in", apiKey: "" },
    activeTab: "analysis",
    layoutMode: "landscape",
    hasSpeechSupport: true,
    hasRollback: false,
  });

  assert.match(landscapeHtml, /000000a0--0d93fa7497/);
  assert.match(landscapeHtml, /전체 5개 세그먼트/);
  assert.doesNotMatch(landscapeHtml, /전체개 세그먼트/);
  assert.match(landscapeHtml, /기본 무료 분석 모드/);
  assert.match(landscapeHtml, /주행 로그 분석/);
  assert.match(landscapeHtml, /AI 모델 설정/);
  assert.match(landscapeHtml, /btnStartAnalysis/);
  assert.match(landscapeHtml, /btnToggleLayout/);
  assert.match(landscapeHtml, /autotuner-mode-landscape/);
  assert.match(landscapeHtml, /가로 모드/);

  const portraitHtml = renderAutoTunerHtml({
    route: "000000a0--0d93fa7497",
    segmentCount: 2,
    isAllSegments: false,
    aiConfig: { provider: "free", model: "built-in", apiKey: "" },
    activeTab: "analysis",
    layoutMode: "portrait",
    hasSpeechSupport: true,
    hasRollback: false,
  });

  assert.match(portraitHtml, /2개 세그먼트/);
  assert.match(portraitHtml, /autotuner-mode-portrait/);
  assert.match(portraitHtml, /세로 모드/);

  const unselectedHtml = renderAutoTunerHtml({
    route: "000000a0--0d93fa7497",
    segmentCount: 0,
    isAllSegments: true,
    aiConfig: { provider: "free", model: "built-in", apiKey: "" },
    activeTab: "analysis",
  });
  assert.match(unselectedHtml, /전체 세그먼트/);
  assert.doesNotMatch(unselectedHtml, /전체개 세그먼트/);
});

test("renderPlaceholderHtml renders guide description for initial state", () => {
  const html = renderPlaceholderHtml();
  assert.match(html, /AI 주행 데이터 진단 대기 중/);
  assert.match(html, /주행로그 AI 분석 시작/);
});

test("renderResultsHtml renders diagnosis summary, parameter table, and rollback when active", () => {
  const mockResult = {
    isFreeMode: true,
    summary: "선행차 급출발 시 CruiseMaxVals1과 DynamicTFollow로 인한 급가속 현상 진단",
    rootCause: "DynamicTFollow 30으로 인해 목표거리가 급단축되고 가속도 페널티가 완화되어 피크 가속도 1.98 m/s^2 발생",
    recommendedParams: [
      {
        name: "CruiseMaxVals1",
        current: "200",
        recommended: "145",
        reason: "10km/h 가속 상한을 1.45 m/s^2로 제한하여 급출발 충격 완화",
      },
      {
        name: "DynamicTFollow",
        current: "30",
        recommended: "12",
        reason: "선행차 가속 시 차간거리 목표 급변동 억제",
      },
    ],
  };

  const html = renderResultsHtml(mockResult, true);
  assert.match(html, /CruiseMaxVals1/);
  assert.match(html, /200/);
  assert.match(html, /145/);
  assert.match(html, /DynamicTFollow/);
  assert.match(html, /btnApplySelectedParams/);
  assert.match(html, /btnRollbackParams/);
  assert.match(html, /롤백/);
  assert.match(html, /기본 무료/);
});

test("getInitialLayoutMode defaults safely in non-browser / node environment", () => {
  const mode = getInitialLayoutMode();
  assert.ok(mode === "landscape" || mode === "portrait");
});

test("renderRollbackModalHtml displays all parameters and their restoration values in table", () => {
  const mockRollbackParams = {
    LateralTorqueKpV: 120,
    SteerActuatorDelay: 30,
    LatSmoothSec: 13,
  };
  const mockCurrentParams = {
    LateralTorqueKpV: 135,
    SteerActuatorDelay: 25,
    LatSmoothSec: 8,
  };
  const html = renderRollbackModalHtml(mockRollbackParams, mockCurrentParams);
  assert.match(html, /직전 파라미터 설정 롤백 확인/);
  assert.match(html, /3개/);
  assert.match(html, /LateralTorqueKpV/);
  assert.match(html, /135/);
  assert.match(html, /120/);
  assert.match(html, /SteerActuatorDelay/);
  assert.match(html, /25/);
  assert.match(html, /30/);
  assert.match(html, /현재값 → 복원값/);
  assert.match(html, /btnConfirmRollbackModal/);
  assert.match(html, /btnCancelRollbackModal/);
  assert.match(html, /btnToggleAllRollbackParams/);
  assert.match(html, /autotuner-rollback-check/);
});

test("renderAutoTunerHtml, renderResultsHtml and renderRollbackModalHtml support English and Chinese i18n", () => {
  // Mock English getUIText
  const enStrings = {
    ai_tuning_tab_diagnose: "Driving Log Analysis",
    ai_tuning_tab_settings: "AI Model Settings",
    ai_tuning_start_analysis_btn: "Start AI Log Analysis",
    ai_tuning_report_title: "AI Diagnosis Report",
    ai_tuning_rollback_title: "Rollback Previous Parameters",
    ai_tuning_all_segments: "All {count} segments",
  };

  globalThis.getUIText = (key, fallback, vars) => {
    let s = enStrings[key] || fallback;
    if (vars && typeof vars === "object") {
      for (const [k, v] of Object.entries(vars)) {
        s = s.replace(new RegExp(`\\{${k}\\}`, "g"), String(v));
      }
    }
    return s;
  };

  const enHtml = renderAutoTunerHtml({
    route: "000000a0--0d93fa7497",
    segmentCount: 4,
    isAllSegments: true,
    aiConfig: { provider: "free", model: "built-in" },
    activeTab: "analysis",
  });

  assert.match(enHtml, /Driving Log Analysis/);
  assert.match(enHtml, /AI Model Settings/);
  assert.match(enHtml, /Start AI Log Analysis/);
  assert.match(enHtml, /All 4 segments/);

  // Mock Chinese getUIText
  const zhStrings = {
    ai_tuning_tab_diagnose: "行车日志分析",
    ai_tuning_tab_settings: "AI 模型设置",
    ai_tuning_start_analysis_btn: "开始 AI 日志分析",
    ai_tuning_report_title: "AI 诊断报告",
    ai_tuning_rollback_title: "确认回滚上一次参数设置",
    ai_tuning_all_segments: "全部 {count} 个分段",
  };

  globalThis.getUIText = (key, fallback, vars) => {
    let s = zhStrings[key] || fallback;
    if (vars && typeof vars === "object") {
      for (const [k, v] of Object.entries(vars)) {
        s = s.replace(new RegExp(`\\{${k}\\}`, "g"), String(v));
      }
    }
    return s;
  };

  const zhHtml = renderAutoTunerHtml({
    route: "000000a0--0d93fa7497",
    segmentCount: 6,
    isAllSegments: true,
    aiConfig: { provider: "free", model: "built-in" },
    activeTab: "analysis",
  });

  assert.match(zhHtml, /行车日志分析/);
  assert.match(zhHtml, /AI 模型设置/);
  assert.match(zhHtml, /开始 AI 日志分析/);
  assert.match(zhHtml, /全部 6 个分段/);

  const zhModalHtml = renderRollbackModalHtml({ TestParam: 10 }, { TestParam: 20 });
  assert.match(zhModalHtml, /确认回滚上一次参数设置/);

  delete globalThis.getUIText;
});

test("buildSystemPrompt and buildUserPrompt support Korean, English, and Chinese with driver overrides", () => {
  const promptKo = buildSystemPrompt("ko");
  assert.match(promptKo, /Korean/);
  const promptEn = buildSystemPrompt("en");
  assert.match(promptEn, /English/);
  const promptZh = buildSystemPrompt("zh");
  assert.match(promptZh, /Simplified Chinese/);

  const mockTelemetry = {
    route: "test-route",
    segmentCount: 2,
    stats: {
      driverOverrides: { gas: 1, brake: 2, steer: 1, total: 4, included: true }
    },
    episodes: [],
    currentParams: {},
  };

  // With driver overrides included
  const userPromptEn = buildUserPrompt(mockTelemetry, "", { lang: "en", includeDriverOverride: true });
  assert.match(userPromptEn, /DRIVER MANUAL OVERRIDE INTERVENTIONS/);
  assert.match(userPromptEn, /Gas: 1, Brake: 2, Steer: 1, Total: 4/);
  assert.match(userPromptEn, /strictly in English/);

  const userPromptZh = buildUserPrompt(mockTelemetry, "", { lang: "zh", includeDriverOverride: true });
  assert.match(userPromptZh, /DRIVER MANUAL OVERRIDE INTERVENTIONS/);
  assert.match(userPromptZh, /strictly in Simplified Chinese/);

  // With driver overrides excluded
  const userPromptExcluded = buildUserPrompt(mockTelemetry, "", { lang: "en", includeDriverOverride: false });
  assert.doesNotMatch(userPromptExcluded, /DRIVER MANUAL OVERRIDE INTERVENTIONS/);
});

test("Free heuristic mode generates localized outputs in English and Chinese with driver override feedback", async () => {
  const mockTelemetry = {
    route: "test-route",
    segmentCount: 3,
    stats: {
      maxTargetAccel: 1.8,
      minAccel: -1.5,
      driverOverrides: { gas: 0, brake: 2, steer: 0, total: 2, included: true }
    },
    episodes: [],
    currentParams: { CruiseMaxVals1: "200", DynamicTFollow: "30" },
  };

  // English Free Mode with Brake Overrides
  const enResult = await callAiTuner(mockTelemetry, "", { provider: "free" }, null, {
    lang: "en",
    includeDriverOverride: true,
  });
  assert.match(enResult.summary, /Cruise acceleration ceiling/);
  assert.match(enResult.rootCause, /driver manual brake interventions/);
  assert.match(enResult.recommendedParams[0].reason, /Lowers 10 km\/h acceleration ceiling/);

  // Chinese Free Mode with Brake Overrides
  const zhResult = await callAiTuner(mockTelemetry, "", { provider: "free" }, null, {
    lang: "zh",
    includeDriverOverride: true,
  });
  assert.match(zhResult.summary, /调低巡航加速度上限/);
  assert.match(zhResult.rootCause, /手动刹车接管/);
  assert.match(zhResult.recommendedParams[0].reason, /避免跟车起步时突兀窜车/);
});

test("renderAutoTunerHtml renders driver override option card and respects checked state", () => {
  const htmlUnchecked = renderAutoTunerHtml({
    route: "test-route",
    includeDriverOverride: false,
  });
  assert.match(htmlUnchecked, /chkIncludeDriverOverride/);
  assert.match(htmlUnchecked, /autotuner-override-box/);
  assert.match(htmlUnchecked, /운전자 수동조작\(Gas\/Brake\/Steer\) 반영/);
  assert.doesNotMatch(htmlUnchecked, /id="chkIncludeDriverOverride"[^>]*checked/);

  const htmlChecked = renderAutoTunerHtml({
    route: "test-route",
    includeDriverOverride: true,
  });
  assert.match(htmlChecked, /id="chkIncludeDriverOverride"[^>]*checked/);
});

test("buildUserPrompt injects sourceCodeReference and paramDescriptions, and Free mode recommends TurnSpeedControlMode", async () => {
  const promptKo = buildSystemPrompt("ko");
  assert.match(promptKo, /min\(cruiseTarget, carrotMan\.desiredSpeed\)/);
  assert.match(promptKo, /TurnSpeedControlMode/);
  assert.match(promptKo, /CruiseEcoControl/);

  const mockTelemetry = {
    route: "test-route",
    segmentCount: 1,
    stats: {},
    episodes: [],
    currentParams: { TurnSpeedControlMode: "3", AutoCurveSpeedFactor: "100" },
    paramDescriptions: {
      TurnSpeedControlMode: {
        title: "TurnSpeedControlMode",
        descr: "0:not use, 1:vision, 2:vision+route, 3:route(always)",
      }
    },
    sourceCodeReference: "# Speed Arbitration: v_cruise = min(cruiseTarget, carrotMan.desiredSpeed)",
  };

  const userPrompt = buildUserPrompt(mockTelemetry, "코너에서 속도가 안 줄어들어요", { lang: "ko" });
  assert.match(userPrompt, /ACTIVE PARAMETER DEFINITIONS & SPECIFICATIONS/);
  assert.match(userPrompt, /CARROTPILOT CORE CONTROL SOURCE CODE REFERENCE/);
  assert.match(userPrompt, /min\(cruiseTarget, carrotMan\.desiredSpeed\)/);
  assert.match(userPrompt, /Do NOT assume control contention between Eco and Curve deceleration/);

  // In Free Mode, reporting curve issue when TurnSpeedControlMode is 3 recommends switching to 1
  const freeResult = await callAiTuner(mockTelemetry, "코너 커브 진입 시 속도가 안 줄고 밀려요", { provider: "free" }, null, { lang: "ko" });
  const tscmParam = freeResult.recommendedParams.find(p => p.name === "TurnSpeedControlMode");
  assert.ok(tscmParam, "TurnSpeedControlMode should be recommended when curve issue reported with mode 3");
  assert.strictEqual(tscmParam.recommended, "1");
  assert.match(tscmParam.reason, /비전 카메라 기반 커브 감속/);
});

test("Comprehensive longitudinal + lateral + Drive Report quality integration in Free mode, prompts, and view", async () => {
  const richTelemetry = {
    route: "0000018e--87990d1619",
    segmentCount: 12,
    sampledSegmentCount: 8,
    stats: { maxTargetAccel: 1.5, minAccel: -2.5 },
    episodes: [],
    currentParams: {
      LongitudinalControlMode: "0",
      CruiseMaxVals2: "115",
      CruiseMaxVals3: "100",
      TFollowGap1: "105",
      StopDistanceCarrot: "450",
      TurnSpeedControlMode: "3",
      LateralTorqueAccelFactor: "2500",
      SteerActuatorDelay: "30",
    },
    driveReportQuality: {
      source: "matched_drive_report",
      sampledSegments: 8,
      totalSegments: 12,
      reference: {
        report_id: "20261218_150241",
        time_range_label: "2026-12-18 14:40 ~ 15:02",
        distance_km: 14.2,
        duration_text: "22분 41초",
        score: 79,
        grade: "B",
        ratios: { auto_pct: 86, steer_pct: 5, pedal_pct: 9 },
        speed: { long_score: 78, lat_score: 88, long_jerk_rms: 1.05, lat_accel_peak: 1.75, lat_accel_rms: 0.42 },
        hard_brakes: { total_count: 1, auto_count: 1, manual_count: 0 },
        deductions: [{ reason: "자동주행 급정거 1회", points: -6 }],
      },
      modelHealth: { model_label: "Scarab", status: "PASS", inference_avg_ms: 33.9 },
    },
    longitudinalAnalysis: {
      controlMode: "carrot",
      controlModeLabel: "CarrotPilot",
      score: 78,
      status: "fair",
      jerkRms: 1.05,
      aEgoP95: 1.42,
      maxTargetAccel: 1.5,
      minAccel: -2.5,
      openRoadSurgeCount: 4,
      catchupSurgeCount: 0,
      hardBrakeAutoCount: 1,
      lowSpeedFollow: { sampleCount: 20, avgDRelM: 18.0, avgDesiredDistM: 11.0, avgTGapSec: 1.5, wideGapRatioPct: 42.0 },
      curveSpeedMismatchCount: 3,
      findings: ["open_road_surge", "harsh_decel", "low_speed_wide_gap", "curve_speed_mismatch"],
    },
    lateralAnalysis: {
      steerControlType: "torque",
      score: 88,
      status: "good",
      latAccelRms: 0.42,
      latAccelPeak: 1.75,
      steerErrP95Deg: 3.1,
      curveSteerErrP95Deg: 3.4,
      curveSaturationRatePct: 16.0,
      laneCenterOffsetMeanM: 0.21,
      steerOverrideCount: 2,
      curveSteerOverrideCount: 1,
      findings: ["high_steer_tracking_error", "curve_steer_saturation", "lane_center_bias"],
    },
  };

  const userPrompt = buildUserPrompt(richTelemetry, "", { lang: "ko" });
  assert.match(userPrompt, /DRIVE REPORT QUALITY REFERENCE/);
  assert.match(userPrompt, /LONGITUDINAL CONTROL DIAGNOSTICS/);
  assert.match(userPrompt, /LATERAL CONTROL DIAGNOSTICS/);

  const res = await callAiTuner(richTelemetry, "", { provider: "free" }, null, { lang: "ko" });
  assert.equal(res.driveQuality.score, 79);
  assert.equal(res.driveQuality.grade, "B");
  assert.equal(res.longitudinalReview.score, 78);
  assert.equal(res.lateralReview.score, 88);
  assert.match(res.summary, /79점/);
  assert.ok(res.recommendedParams.some(p => p.name === "CruiseMaxVals2"));
  assert.ok(res.recommendedParams.some(p => p.name === "LateralTorqueAccelFactor"));
  assert.ok(res.recommendedParams.some(p => p.name === "TurnSpeedControlMode"));

  const html = renderResultsHtml(res, true);
  assert.match(html, /주행 리포트 품질 요약/);
  assert.match(html, /종방향 제어 분석/);
  assert.match(html, /횡방향 제어 분석/);
  assert.match(html, /Scarab/);
  assert.match(html, /자동주행 급정거 1회/);

  // Verify OP 1.0 hybrid mode avoids recommending Carrot-only CruiseMaxVals* and picks LongitudinalPersonality instead
  const op1Telemetry = {
    ...richTelemetry,
    currentParams: { LongitudinalControlMode: "1", LongitudinalPersonality: "1" },
    longitudinalAnalysis: {
      ...richTelemetry.longitudinalAnalysis,
      controlMode: "op1_hybrid",
      controlModeLabel: "OP 1.0 순정(하이브리드)",
      findings: ["open_road_surge"],
    },
    lateralAnalysis: { ...richTelemetry.lateralAnalysis, findings: [] },
  };
  const op1Res = await callAiTuner(op1Telemetry, "", { provider: "free" }, null, { lang: "ko" });
  assert.ok(!op1Res.recommendedParams.some(p => p.name.startsWith("CruiseMaxVals")));
  assert.ok(op1Res.recommendedParams.some(p => p.name === "LongitudinalPersonality"));

  // Verify angle-steering vehicles avoid LateralTorque* and instead tune SteerRatioRate/SteerActuatorDelay/AutoCurveSpeedFactor
  const angleTelemetry = {
    ...richTelemetry,
    currentParams: {
      ...richTelemetry.currentParams,
      TurnSpeedControlMode: "1",
      AutoCurveSpeedFactor: "100",
      SteerRatioRate: "100",
      SteerActuatorDelay: "30",
    },
    lateralAnalysis: {
      ...richTelemetry.lateralAnalysis,
      steerControlType: "angle",
      findings: ["high_steer_tracking_error", "curve_steer_saturation", "high_lat_accel_peak"],
    },
  };
  const angleRes = await callAiTuner(angleTelemetry, "", { provider: "free" }, null, { lang: "ko" });
  assert.ok(!angleRes.recommendedParams.some(p => p.name.startsWith("LateralTorque")));
  assert.ok(angleRes.recommendedParams.some(p => p.name === "SteerRatioRate"));
  assert.ok(angleRes.recommendedParams.some(p => p.name === "SteerActuatorDelay"));
  assert.ok(angleRes.recommendedParams.some(p => p.name === "AutoCurveSpeedFactor"));
});

test("buildUserPrompt compacts large paramDescriptions and callAiTuner retries empty Gemini reasoning responses without responseSchema", async () => {
  const bigParams = {};
  const bigDescs = {};
  for (let i = 0; i < 60; i++) {
    bigParams[`HudWidgetOption${i}`] = String(i);
    bigDescs[`HudWidgetOption${i}`] = { title: `Widget ${i}`, descr: "UI option" };
  }
  bigParams.CruiseMaxVals1 = "145";
  bigParams.SteerRatioRate = "100";
  bigDescs.CruiseMaxVals1 = { title: "CruiseMaxVals1", descr: "10km/h accel limit" };
  bigDescs.SteerRatioRate = { title: "SteerRatioRate", descr: "Steer ratio" };

  const telemetry = {
    route: "0000018e--87990d1619",
    segmentCount: 21,
    stats: { maxTargetAccel: 1.58, minAccel: -2.31 },
    episodes: [],
    currentParams: bigParams,
    paramDescriptions: bigDescs,
    driveReportQuality: {
      source: "matched_drive_report",
      sampledSegments: 8,
      totalSegments: 21,
      reference: { report_id: "20261218_150339", score: 74, grade: "B" },
      computed: { score: 88, grade: "A" },
      matchedReport: { report_id: "20261218_150339", score: 74, grade: "B" },
      modelHealth: { model_label: "Scarab", status: "PASS" },
    },
  };

  const compactPrompt = buildUserPrompt(telemetry, "", { lang: "en" });
  assert.match(compactPrompt, /CruiseMaxVals1/);
  assert.match(compactPrompt, /SteerRatioRate/);
  assert.doesNotMatch(compactPrompt, /HudWidgetOption59/);
  assert.doesNotMatch(compactPrompt, /"matchedReport":/);

  const calls = [];
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (_url, init) => {
    const body = JSON.parse(init.body);
    calls.push(body);
    if (calls.length === 1) {
      return {
        ok: true,
        status: 200,
        async json() {
          return {
            candidates: [{
              finishReason: "MAX_TOKENS",
              content: { parts: [{ thought: true, text: "internal thoughts exhausted budget" }] },
            }],
          };
        },
      };
    }
    return {
      ok: true,
      status: 200,
      async json() {
        return {
          candidates: [{
            finishReason: "STOP",
            content: {
              parts: [{
                text: JSON.stringify({
                  summary: "Combined Gemini analysis succeeded",
                  rootCause: "Refined longitudinal and lateral parameters",
                  recommendedParams: [
                    { name: "SteerRatioRate", current: "100", recommended: "98", reason: "Sharpen curve angle tracking" },
                  ],
                }),
              }],
            },
          }],
        };
      },
    };
  };

  try {
    const aiRes = await callAiTuner(
      telemetry,
      "Aggressive Lead Catch-up",
      { provider: "gemini", model: "gemini-4-neon", apiKey: "test-key" },
      null,
      { lang: "en" },
    );
    assert.equal(calls.length, 2);
    assert.equal(calls[0].generationConfig.maxOutputTokens, 16384);
    assert.ok(calls[0].generationConfig.responseSchema);
    assert.equal(calls[1].generationConfig.maxOutputTokens, 16384);
    assert.equal(calls[1].generationConfig.responseSchema, undefined);
    assert.equal(aiRes.summary, "Combined Gemini analysis succeeded");
    assert.equal(aiRes.recommendedParams[0].name, "SteerRatioRate");
    assert.equal(aiRes.driveQuality.score, 74);
  } finally {
    globalThis.fetch = origFetch;
  }
});

test("controlPrecision propagates into buildUserPrompt and buildComprehensiveEvaluation", () => {
  const cp = {
    has_data: true,
    longitudinal: { accel_track_err_rms: 0.52, decel_track_err_rms: 0.31, act_track_err_rms: 0.22, two_stage_stop_count: 2, departure_delay_avg_s: 0.5, departure_count: 3 },
    lead_follow: { follow_time_s: 200, follow_ratio_pct: 55, v_rel_rms: 0.9, decel_reaction_avg_s: 0.82, decel_event_count: 4, accel_reaction_avg_s: 0.4, accel_event_count: 3 },
    lateral: { lat_err_rms: 0.2, curve_lat_err_rms: 0.36, saturation_pct: 10.5, oscillation_count: 3, angle_offset_avg_deg: 0.4, active_time_s: 250 },
  };
  const telemetry = {
    route: "000001a0--test",
    segmentCount: 5,
    stats: {},
    episodes: [],
    currentParams: { LongitudinalControlMode: "0" },
    driveReportQuality: {
      source: "matched_drive_report",
      sampledSegments: 5,
      totalSegments: 5,
      reference: { score: 80, grade: "B", speed: { long_score: 78, lat_score: 79 } },
      controlPrecision: cp,
    },
  };
  const prompt = buildUserPrompt(telemetry, "Check precision", { lang: "en" });
  assert.match(prompt, /"controlPrecision"/);
  assert.match(prompt, /two_stage_stop_count/);

  const ev = buildComprehensiveEvaluation(telemetry, { lang: "en" });
  assert.equal(ev.driveQuality.controlPrecision.longitudinal.two_stage_stop_count, 2);
  assert.ok(ev.longitudinalReview.improvements.some((s) => /Two-stage stop/i.test(s)));
  assert.ok(ev.longitudinalReview.improvements.some((s) => /deceleration reaction/i.test(s)));
  assert.ok(ev.longitudinalReview.improvements.some((s) => /tracking error/i.test(s)));
  assert.ok(ev.lateralReview.improvements.some((s) => /lateral accel tracking error/i.test(s)));
  assert.ok(ev.lateralReview.improvements.some((s) => /saturated/i.test(s)));
  assert.ok(ev.lateralReview.improvements.some((s) => /oscillation/i.test(s)));
});



