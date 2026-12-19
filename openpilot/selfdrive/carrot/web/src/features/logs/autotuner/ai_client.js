/**
 * AutoTuner AI Client: Supports Default Free (Built-in Rules), Google Gemini, OpenAI, Anthropic Claude, xAI Grok, and Custom endpoints.
 */

const STORAGE_KEY = "carrot_autotuner_ai_config";
const STORAGE_ROLLBACK_KEY = "carrot_autotuner_rollback_snapshot";

export const AI_PROVIDERS = Object.freeze({
  free: {
    name: "기본 무료 AI 분석 (API 키 불필요)",
    defaultModel: "built-in",
    models: ["built-in (규칙 기반 경량 분석)"],
    isFree: true,
  },
  gemini: {
    name: "Google Gemini",
    defaultModel: "",
    models: [],
    endpoint: "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}",
    modelsApi: "https://generativelanguage.googleapis.com/v1beta/models?key={key}",
  },
  openai: {
    name: "OpenAI",
    defaultModel: "",
    models: [],
    endpoint: "https://api.openai.com/v1/chat/completions",
    modelsApi: "https://api.openai.com/v1/models",
  },
  claude: {
    name: "Anthropic Claude",
    defaultModel: "",
    models: [],
    endpoint: "https://api.anthropic.com/v1/messages",
    modelsApi: "https://api.anthropic.com/v1/models",
  },
  grok: {
    name: "xAI Grok",
    defaultModel: "",
    models: [],
    endpoint: "https://api.x.ai/v1/chat/completions",
    modelsApi: "https://api.x.ai/v1/models",
  },
  custom: {
    name: "Custom (OpenAI 호환)",
    defaultModel: "default",
    models: ["default"],
    endpoint: "http://localhost:11434/v1/chat/completions",
    modelsApi: "http://localhost:11434/v1/models",
  },
});

export function loadAiConfig() {
  let cfg = null;
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) cfg = JSON.parse(raw);
  } catch {}

  if (!cfg || typeof cfg !== "object") {
    cfg = {
      provider: "free",
      model: "built-in",
      keys: {},
      selectedModels: {},
      cachedModels: {},
      apiKey: "",
      customEndpoint: "",
    };
  }

  if (!cfg.keys || typeof cfg.keys !== "object") cfg.keys = {};
  if (!cfg.selectedModels || typeof cfg.selectedModels !== "object") cfg.selectedModels = {};
  if (!cfg.cachedModels || typeof cfg.cachedModels !== "object") cfg.cachedModels = {};

  if (cfg.apiKey && cfg.provider && cfg.provider !== "free" && !cfg.keys[cfg.provider]) {
    cfg.keys[cfg.provider] = cfg.apiKey;
  }

  const p = cfg.provider || "free";
  if (p !== "free") {
    if (cfg.keys[p]) cfg.apiKey = cfg.keys[p];
    if (cfg.selectedModels[p]) {
      cfg.model = cfg.selectedModels[p];
    }
  } else {
    cfg.model = "built-in";
  }

  return cfg;
}

export async function syncAiConfigWithServer() {
  const localCfg = loadAiConfig();
  try {
    const res = await fetch("/api/autotune/config");
    if (res.ok) {
      const data = await res.json();
      const serverCfg = data?.config;
      if (serverCfg && typeof serverCfg === "object" && Object.keys(serverCfg).length > 0) {
        const mergedKeys = { ...(localCfg.keys || {}), ...(serverCfg.keys || {}) };
        const mergedSelectedModels = { ...(localCfg.selectedModels || {}), ...(serverCfg.selectedModels || {}) };
        const mergedCachedModels = { ...(localCfg.cachedModels || {}), ...(serverCfg.cachedModels || {}) };

        // Prefer the provider that has an active key or was explicitly saved on server
        let activeProvider = serverCfg.provider || localCfg.provider || "free";
        if (activeProvider === "free" && localCfg.provider && localCfg.provider !== "free" && mergedKeys[localCfg.provider]) {
          activeProvider = localCfg.provider;
        }

        const merged = {
          provider: activeProvider,
          model: serverCfg.model || localCfg.model || (activeProvider === "free" ? "built-in" : (mergedSelectedModels[activeProvider] || "")),
          apiKey: activeProvider !== "free" ? (mergedKeys[activeProvider] || "") : "",
          customEndpoint: serverCfg.customEndpoint || localCfg.customEndpoint || "",
          keys: mergedKeys,
          selectedModels: mergedSelectedModels,
          cachedModels: mergedCachedModels,
        };

        if (activeProvider !== "free" && merged.keys[activeProvider]) {
          merged.apiKey = merged.keys[activeProvider];
          if (merged.selectedModels[activeProvider]) {
            merged.model = merged.selectedModels[activeProvider];
          }
        }

        localStorage.setItem(STORAGE_KEY, JSON.stringify(merged));

        // Two-way sync: if local had keys or provider server was missing, update server
        const localKeyCount = Object.keys(localCfg.keys || {}).length;
        const serverKeyCount = Object.keys(serverCfg.keys || {}).length;
        if (localKeyCount > serverKeyCount || (localCfg.provider !== "free" && serverCfg.provider === "free")) {
          saveAiConfig(merged);
        }

        return merged;
      } else if (localCfg && (localCfg.apiKey || Object.keys(localCfg.keys || {}).length > 0 || localCfg.provider !== "free")) {
        // Server was empty or default, sync local config to server so it survives across devices and reboots
        saveAiConfig(localCfg);
      }
    }
  } catch {}
  return localCfg;
}

export function saveAiConfig(config) {
  try {
    if (config && typeof config === "object") {
      if (!config.keys) config.keys = {};
      if (!config.selectedModels) config.selectedModels = {};
      if (!config.cachedModels) config.cachedModels = {};

      const p = config.provider || "free";
      if (p !== "free") {
        if (config.apiKey) {
          config.keys[p] = config.apiKey;
        }
        if (config.model && config.model !== "built-in") {
          config.selectedModels[p] = config.model;
        }
      }
      localStorage.setItem(STORAGE_KEY, JSON.stringify(config));

      // Push to device server params asynchronously so it persists on comma 3/3X and syncs to any client/browser
      fetch("/api/autotune/config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ config }),
      }).catch(() => {});
    }
  } catch {}
}

export function loadRollbackSnapshot() {
  try {
    const raw = localStorage.getItem(STORAGE_ROLLBACK_KEY);
    if (raw) {
      const snap = JSON.parse(raw);
      if (snap && snap.params && Object.keys(snap.params).length > 0) {
        return snap;
      }
    }
  } catch {}
  return null;
}

export function saveRollbackSnapshot(params, currentApplied = {}) {
  try {
    if (params && typeof params === "object" && Object.keys(params).length > 0) {
      const data = {
        timestamp: Date.now(),
        params,
        currentApplied: (currentApplied && typeof currentApplied === "object") ? currentApplied : {},
      };
      localStorage.setItem(STORAGE_ROLLBACK_KEY, JSON.stringify(data));
      return data;
    }
  } catch {}
  return null;
}

export function clearRollbackSnapshot() {
  try {
    localStorage.removeItem(STORAGE_ROLLBACK_KEY);
  } catch {}
}

export async function fetchAvailableModels(providerKey, apiKey, customEndpoint = "") {
  const provider = AI_PROVIDERS[providerKey];
  if (!provider) return [];
  if (provider.isFree) return provider.models;

  const key = apiKey?.trim();

  try {
    if (providerKey === "gemini") {
      if (!key) return [];
      const url = provider.modelsApi.replace("{key}", key);
      const res = await fetch(url);
      const data = await res.json();
      if (!res.ok || !Array.isArray(data.models)) {
        throw new Error(data?.error?.message || `HTTP ${res.status}`);
      }
      const names = data.models
        .filter((m) => m.supportedGenerationMethods?.includes("generateContent"))
        .map((m) => m.name.replace(/^models\//, ""))
        .filter((n) => !n.includes("embedding") && !n.includes("aqa") && !n.includes("imagen"));

      // Sort models logically
      names.sort((a, b) => {
        if (a.includes("3.7") && !b.includes("3.7")) return -1;
        if (!a.includes("3.7") && b.includes("3.7")) return 1;
        if (a.includes("2.5") && !b.includes("2.5")) return -1;
        if (!a.includes("2.5") && b.includes("2.5")) return 1;
        if (a.includes("2.0") && !b.includes("2.0")) return -1;
        if (!a.includes("2.0") && b.includes("2.0")) return 1;
        return a.localeCompare(b);
      });
      return names;

    } else if (providerKey === "openai" || providerKey === "grok" || providerKey === "custom") {
      let url = provider.modelsApi;
      if (providerKey === "custom" && customEndpoint) {
        url = customEndpoint.replace(/\/chat\/completions\/?$/, "") + "/models";
      }
      const headers = { "Content-Type": "application/json" };
      if (key) headers["Authorization"] = `Bearer ${key}`;

      const res = await fetch(url, { headers });
      const data = await res.json();
      if (!res.ok || !Array.isArray(data.data)) {
        throw new Error(data?.error?.message || `HTTP ${res.status}`);
      }
      let modelList = data.data.map((m) => m.id);
      if (providerKey === "openai") {
        modelList = modelList.filter((id) => (
          id.startsWith("gpt-") || id.startsWith("o1") || id.startsWith("o3") || id.startsWith("chatgpt")
        ));
      }
      modelList.sort();
      return modelList;

    } else if (providerKey === "claude") {
      if (!key) return [];
      const res = await fetch(provider.modelsApi, {
        headers: {
          "x-api-key": key,
          "anthropic-version": "2023-06-01",
          "dangerously-allow-browser": "true",
        },
      });
      const data = await res.json();
      if (res.ok && Array.isArray(data.data)) {
        const names = data.data.map((m) => m.id);
        return names;
      }
      return ["claude-3-7-sonnet-20250219", "claude-3-5-sonnet-20241022", "claude-3-5-haiku-20241022", "claude-3-opus-20240229"];
    }
  } catch (err) {
    console.warn(`[AutoTuner] Failed to fetch live models for ${providerKey}:`, err);
    throw err;
  }

  return [];
}

/**
 * Built-in Rule-based Diagnostic Analyzer (Free Mode without API Key)
 */
export function getActiveLanguage(options = null) {
  if (options?.lang && ["ko", "en", "zh"].includes(options.lang)) {
    return options.lang;
  }
  try {
    const cur = typeof globalThis.getCurrentLanguage === "function"
      ? globalThis.getCurrentLanguage()
      : (typeof LANG !== "undefined" ? LANG : (localStorage.getItem("carrot_lang") || "ko"));
    if (cur === "en" || cur === "zh" || cur === "ko") return cur;
  } catch {}
  return "ko";
}

export function buildSystemPrompt(lang = "ko") {
  const languageNames = {
    ko: "Korean (한국어)",
    en: "English",
    zh: "Simplified Chinese (简体中文)",
  };
  const targetLang = languageNames[lang] || "Korean (한국어)";

  return `You are CarrotPilot AutoTuner AI, an expert autonomous driving engineer specializing in Openpilot CarrotPilot vehicle control tuning.
You will be provided with:
1. Drive Report Quality Reference (\`driveReportQuality\`: matched trip report or segment-computed score/grade, longitudinal/lateral sub-scores, engagement ratios, hard brakes, deductions, and live model health).
2. Structured Longitudinal Control Diagnostics (\`longitudinalAnalysis\`: control mode Carrot vs OP 1.0 hybrid, jerk RMS, acceleration/deceleration tracking, open-road & catch-up surge counts, low-speed follow gap, driver pedal overrides).
3. Structured Lateral Control Diagnostics (\`lateralAnalysis\`: steering control type, lateral accel peak/RMS, steering angle error RMS/p95, curve saturation rate, lane centering offset, driver steering overrides).
4. Driving Telemetry Summary & Key Notable Episodes extracted from recent driving logs, current active parameters, and CarrotPilot Core Control Source Code Snippets.
5. The user's specific complaint/symptom or analysis request.

Your task is to:
1. Perform a comprehensive evaluation of BOTH longitudinal control and lateral control, explicitly referencing the Drive Report quality score/grade and deductions.
2. Analyze root causes of any discomfort, jerk, oscillation, surge, lag, tracking error, saturation, curve speed issues, or driver overrides using physics, control theory, and CarrotPilot parameter domain knowledge.
3. Ground your technical explanation strictly on the provided Source Code Snippets, Telemetry Diagnostics, and Parameter Definitions.
4. Recommend concrete parameter changes with specific target numeric values (respecting LongitudinalControlMode: when set to 1, Carrot-only longitudinal params like CruiseMaxVals*/DynamicTFollow do not apply — tune LongitudinalPersonality or lateral/curve parameters instead).

Key Parameter & Architecture Rules for CarrotPilot:
- Speed Arbitration: Final target speed is \`v_cruise = min(cruiseTarget, carrotMan.desiredSpeed)\`. The lower speed ALWAYS wins. Deceleration from carrotMan strictly overrides cruise speed. There is NEVER any control competition between CruiseEcoControl and Curve Deceleration.
- TurnSpeedControlMode:
  * 0: Disabled (no turn deceleration)
  * 1: Vision-based (\`vturn\` calculated from camera road curvature and lateral acceleration limit)
  * 2: Vision + Route (\`vturn\` + navigation route TBT turn speed)
  * 3: Route only (Navigation route only! CRITICAL: When set to 3, vision \`vturn\` is COMPLETELY EXCLUDED from speed sources. If navigation is not active, curve deceleration will NOT trigger!)
- CruiseEcoControl: When enabled (>0, e.g. 2), sets cruise target to \`set_speed + eco_over_speed\` (+2 km/h) only when vehicle speed is > 3 km/h below cruise set speed. It NEVER prevents, delays, or competes with braking because min() strictly prioritizes lower desiredSpeed.
- AutoCurveSpeedFactor: Scales vision curve sensitivity (default 100). Only takes effect when TurnSpeedControlMode is 1 or 2.
- ModelTurnSpeedFactor: Look-ahead time for future model speed (default 0). Non-zero values (e.g. 80 = 8.0s ahead) look far ahead and multiply by 1.2, which does not provide immediate sharp curve deceleration.
- CruiseMaxVals0~6: Max acceleration limits across speed bins [0, 10, 40, 60, 80, 110, 140 km/h] in hundredths of m/s^2 (e.g. 145 = 1.45 m/s^2). Default is ~160/200/160. Lowering CruiseMaxVals1 (10km/h) to 140~150 prevents harsh catch-up acceleration surges.
- DynamicTFollow: Time-gap dynamic reduction based on lead car acceleration (jLead). Value in hundredths of sec (e.g. 30 = 0.30s). When set too high (>20), lead car acceleration causes target distance to shrink rapidly and halves MPC jerk factor, causing sudden surges. Recommend 10~15 or 0 for smooth following.
- EnableSpeedTF: Speed-scaled follow distance reduction. Value in % (e.g. 20 = 20% reduction at 0km/h scaling up to 100km/h). Recommend 10 or 0 for stable follow distance.
- TFollowGap1~4: Base follow distance for personality gaps in hundredths of sec (e.g. 110, 120, 140, 160).
- AChangeCostStarting: MPC acceleration change cost from standstill. Higher value (20~30) makes departure smoother. Lower value (10) makes departure quicker.
- RadarReactionFactor: Radar reaction multiplier (default 100). Lower (80~90) dampens noisy lead radar jumps.
- StoppingAccel: Final stopping hold accel in hundredths of m/s^2 (e.g. -40 = -0.40 m/s^2).
- StopDistanceCarrot: Target stop distance buffer in cm (e.g. 450 = 4.5m, 500 = 5.0m).
- LongitudinalControlMode:
  * 0: CarrotPilot longitudinal control (uses CruiseMaxVals*, DynamicTFollow, TFollowGap*, AChangeCostStarting, StoppingAccel, StopDistanceCarrot).
  * 1: openpilot 1.0 stock longitudinal + Korean speed camera/bump cap (hybrid). When 1, Carrot-only longitudinal parameters are bypassed; use LongitudinalPersonality (0~2/3) to tune follow gap/aggressiveness.
- LateralTorqueKpV, LateralTorqueKiV, LateralTorqueKf, LateralTorqueFriction, LateralTorqueAccelFactor: Steering torque tuning parameters (only effective for torque steering cars).
- Steer Control Type Rule: Check \`lateralAnalysis.steerControlType\`. When set to \`angle\` (CANFD angle-steering cars such as Genesis G80 FL), do NOT recommend torque-only parameters (\`LateralTorque*\`); instead tune \`SteerActuatorDelay\`, \`SteerRatioRate\`, or curve speed parameters (\`TurnSpeedControlMode\`, \`AutoCurveSpeedFactor\`).
- SteerActuatorDelay: Lateral actuator delay in hundredths of sec (e.g. 30 = 0.30s).
- SteerRatioRate: Steer ratio percentage (default 100).

CRITICAL RESPONSE FORMAT:
You MUST respond with a single, clean JSON object ONLY (enclosed within \`\`\`json ... \`\`\` or raw JSON). Do NOT include conversational text outside the JSON.
All text values ("summary", "rootCause", "reason", and review texts) MUST be written strictly and naturally in ${targetLang}.

JSON Schema:
{
  "summary": "Short 1-2 paragraph executive summary covering Drive Report quality, longitudinal control, and lateral control in ${targetLang}.",
  "rootCause": "Detailed technical explanation grounded in Drive Report quality, longitudinal/lateral diagnostics, and episodes in ${targetLang}.",
  "longitudinalReview": {
    "status": "good | fair | needs_tuning",
    "headline": "One-sentence longitudinal control summary in ${targetLang}.",
    "details": "Concise longitudinal control assessment referencing jerk, surge, braking, and gap metrics in ${targetLang}.",
    "strengths": ["Short strength point in ${targetLang}"],
    "improvements": ["Short improvement point in ${targetLang}"]
  },
  "lateralReview": {
    "status": "good | fair | needs_tuning",
    "headline": "One-sentence lateral control summary in ${targetLang}.",
    "details": "Concise lateral control assessment referencing tracking error, saturation, lane centering, and lateral accel in ${targetLang}.",
    "strengths": ["Short strength point in ${targetLang}"],
    "improvements": ["Short improvement point in ${targetLang}"]
  },
  "recommendedParams": [
    {
      "name": "ParameterName",
      "current": "current_value",
      "recommended": "new_recommended_value",
      "reason": "Clear explanation in ${targetLang} of why this parameter was changed and what effect it will have."
    }
  ]
}
`;
}

export const SYSTEM_PROMPT = buildSystemPrompt("ko");

const _TUNING_PARAM_KEY_RE = /^(Cruise|TFollow|DynamicTFollow|EnableSpeedTF|AChange|Radar|Long|Stop|Lead|Turn|AutoCurve|ModelTurn|MapTurn|Lat|Steer|Accel|Brake|Eco|Jerk|RoadEdge|Lane|Speed|VTurn|Mpc|Pid)/i;

function _filterTuningParams(obj) {
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return obj || {};
  const keys = Object.keys(obj);
  if (keys.length <= 40) return obj;
  const filtered = {};
  for (const k of keys) {
    if (_TUNING_PARAM_KEY_RE.test(k)) {
      filtered[k] = obj[k];
    }
  }
  return Object.keys(filtered).length > 0 ? filtered : obj;
}

function _compactDriveQualityForPrompt(dq) {
  if (!dq || typeof dq !== "object") return null;
  return {
    source: dq.source,
    sampledSegments: dq.sampledSegments,
    totalSegments: dq.totalSegments,
    reference: dq.reference,
    modelHealth: dq.modelHealth,
    controlPrecision: dq.controlPrecision || dq.reference?.control_precision || null,
  };
}

export function buildUserPrompt(telemetryData, userIssueText, options = {}) {
  const lang = getActiveLanguage(options);
  const includeOverrides = options.includeDriverOverride !== undefined
    ? Boolean(options.includeDriverOverride)
    : Boolean(telemetryData?.stats?.driverOverrides?.included);

  const defaultPrompts = {
    ko: "종합 분석 요청: 전반적인 크루즈 가감속 및 조향 상태를 진단하고 승차감과 안정성을 극대화할 최적 파라미터를 추천해주세요.",
    en: "Comprehensive analysis request: Diagnose overall cruise acceleration/deceleration, lead following, and steering behavior, and recommend optimal parameters to maximize ride comfort and stability.",
    zh: "综合分析请求：诊断整体巡航加减速、前车跟随和转向状态，并推荐最优参数以最大化乘坐舒适度和稳定性。",
  };

  const defaultText = defaultPrompts[lang] || defaultPrompts.ko;
  const userText = (userIssueText || "").trim() || defaultText;

  let driveQualitySection = "";
  if (telemetryData?.driveReportQuality) {
    driveQualitySection = `
### DRIVE REPORT QUALITY REFERENCE:
${JSON.stringify(_compactDriveQualityForPrompt(telemetryData.driveReportQuality))}
`;
  }

  let longAnalysisSection = "";
  if (telemetryData?.longitudinalAnalysis) {
    longAnalysisSection = `
### LONGITUDINAL CONTROL DIAGNOSTICS:
${JSON.stringify(telemetryData.longitudinalAnalysis)}
`;
  }

  let latAnalysisSection = "";
  if (telemetryData?.lateralAnalysis) {
    latAnalysisSection = `
### LATERAL CONTROL DIAGNOSTICS:
${JSON.stringify(telemetryData.lateralAnalysis)}
`;
  }

  let overrideSection = "";
  if (includeOverrides && telemetryData?.stats?.driverOverrides) {
    const doStats = telemetryData.stats.driverOverrides;
    overrideSection = `
### DRIVER MANUAL OVERRIDE INTERVENTIONS:
Driver Manual Overrides Included: YES (Gas: ${doStats.gas || 0}, Brake: ${doStats.brake || 0}, Steer: ${doStats.steer || 0}, Total: ${doStats.total || 0})
Note: Driver overrides represent direct driver dissatisfaction with automated behavior (e.g. driver braking due to openpilot accelerating excessively or late deceleration, driver pressing gas due to sluggish departure or excessive gap, driver steering due to lane drift or curve understeer). Please correlate these interventions with the preceding telemetry and recommend compensatory parameter adjustments.
`;
  }

  let paramDescSection = "";
  const filteredParamDescs = _filterTuningParams(telemetryData?.paramDescriptions);
  if (filteredParamDescs && Object.keys(filteredParamDescs).length > 0) {
    paramDescSection = `
### ACTIVE PARAMETER DEFINITIONS & SPECIFICATIONS:
${JSON.stringify(filteredParamDescs)}
`;
  }

  let codeReferenceSection = "";
  if (telemetryData?.sourceCodeReference) {
    codeReferenceSection = `
### CARROTPILOT CORE CONTROL SOURCE CODE REFERENCE:
${telemetryData.sourceCodeReference}
`;
  }

  const langDirectives = {
    ko: "CRITICAL: Write the entire JSON output (summary, rootCause, longitudinalReview, lateralReview, reason) strictly in Korean (한국어로 상세하고 친절하게 작성).",
    en: "CRITICAL: Write the entire JSON output (summary, rootCause, longitudinalReview, lateralReview, reason) strictly in English.",
    zh: "CRITICAL: Write the entire JSON output (summary, rootCause, longitudinalReview, lateralReview, reason) strictly in Simplified Chinese (简体中文).",
  };

  return `### DRIVING TELEMETRY & EPISODES DATA:
Route: ${telemetryData.route || ""} (${telemetryData.segmentCount || 1} segments)
Stats: ${JSON.stringify(telemetryData.stats || {}, null, 2)}
${driveQualitySection}${longAnalysisSection}${latAnalysisSection}${overrideSection}
Key Notable Episodes:
${JSON.stringify(telemetryData.episodes || [], null, 2)}

Current Active Vehicle Parameters:
${JSON.stringify(_filterTuningParams(telemetryData.currentParams))}
${paramDescSection}${codeReferenceSection}
### USER COMPLAINT / ISSUE DESCRIPTION:
${userText}

CRITICAL INSTRUCTIONS:
1. Ground your technical explanation strictly on the provided Drive Report Quality Reference (including controlPrecision when present: accel/decel tracking error, 2-stage stops, departure delay, lead reaction delay, curve lateral error, torque saturation, corner oscillation), Longitudinal/Lateral Diagnostics, Source Code Reference, Parameter Definitions, and carrotMan telemetry (desiredSpeed, desiredSource, vTurnSpeed).
2. Always evaluate BOTH longitudinal and lateral control in your diagnosis, explicitly citing the Drive Report score/grade and deductions when available.
3. Do NOT assume control contention between Eco and Curve deceleration; check the min() speed arbitration code snippet.
4. If a turn/curve was not decelerated, check if TurnSpeedControlMode excluded vturn (Mode 3 excludes vision vturn!) or if desiredSource was 'model' instead of 'vturn'.
5. Output the JSON response matching the required schema.

${langDirectives[lang] || langDirectives.ko}`;
}

function _statusFromScore(score) {
  if (score >= 85) return "good";
  if (score >= 70) return "fair";
  return "needs_tuning";
}

function _statusLabel(status, lang) {
  if (lang === "en") {
    return status === "good" ? "Good" : status === "fair" ? "Fair" : "Needs Tuning";
  }
  if (lang === "zh") {
    return status === "good" ? "良好" : status === "fair" ? "一般" : "建议调校";
  }
  return status === "good" ? "양호" : status === "fair" ? "보통" : "튜닝 권장";
}

export function buildComprehensiveEvaluation(telemetryData, options = {}) {
  const lang = getActiveLanguage(options);
  const stats = telemetryData?.stats || {};
  const dqRaw = telemetryData?.driveReportQuality || null;
  const la = telemetryData?.longitudinalAnalysis || null;
  const lat = telemetryData?.lateralAnalysis || null;
  const currentParams = telemetryData?.currentParams || {};

  const ref = dqRaw?.reference || {};
  const refSpeed = ref.speed || {};
  const refRatios = ref.ratios || {};
  const refHb = ref.hard_brakes || {};
  const mh = dqRaw?.modelHealth || null;
  const cp = dqRaw?.controlPrecision || ref.control_precision || null;

  const isCarrotOp1 = String(currentParams.LongitudinalControlMode ?? "0").trim() === "1" || la?.controlMode === "op1_hybrid";
  const modeLabel = la?.controlModeLabel || (isCarrotOp1 ? "OP 1.0 순정(하이브리드)" : "CarrotPilot");

  const longJerk = la?.jerkRms ?? refSpeed.long_jerk_rms ?? 0;
  const longScoreFallback = Math.round(Math.max(35, Math.min(100, 100 - Math.max(0, longJerk - 0.15) * 20)));
  const longScore = Number.isFinite(Number(la?.score)) ? Number(la.score)
    : (Number.isFinite(Number(refSpeed.long_score)) ? Number(refSpeed.long_score) : longScoreFallback);

  const latPeak = lat?.latAccelPeak ?? refSpeed.lat_accel_peak ?? 0;
  const latRms = lat?.latAccelRms ?? refSpeed.lat_accel_rms ?? 0;
  const latScoreFallback = Math.round(Math.max(30, Math.min(100, 100 - Math.max(0, latPeak - 0.8) * 10 - Math.max(0, latRms - 0.4) * 12)));
  const latScore = Number.isFinite(Number(lat?.score)) ? Number(lat.score)
    : (Number.isFinite(Number(refSpeed.lat_score)) ? Number(refSpeed.lat_score) : latScoreFallback);

  const autoHb = la?.hardBrakeAutoCount ?? refHb.auto_count ?? 0;
  const manualHb = la?.hardBrakeManualCount ?? refHb.manual_count ?? 0;
  const totalHb = Number.isFinite(Number(refHb.total_count)) ? Number(refHb.total_count) : (autoHb + manualHb);

  const overallScore = Number.isFinite(Number(ref.score))
    ? Number(ref.score)
    : Math.max(0, Math.min(100, Math.round(100 - Math.min(24, autoHb * 6) - Math.min(32, manualHb * 8) - Math.min(15, (100 - longScore) * 0.4) - Math.min(10, (100 - latScore) * 0.3))));
  const overallGrade = ref.grade || (overallScore >= 92 ? "S" : overallScore >= 82 ? "A" : overallScore >= 70 ? "B" : "C");

  const dqSource = dqRaw?.source || (dqRaw?.matchedReport ? "matched_drive_report" : "segment_computed");
  const sourceLabel = lang === "en"
    ? (dqSource === "matched_drive_report" ? "Matched Drive Report" : dqSource === "segment_computed_with_report_ref" ? "Segment Metrics + Drive Report Ref" : "Selected Segment Metrics")
    : lang === "zh"
    ? (dqSource === "matched_drive_report" ? "已匹配行车报告" : dqSource === "segment_computed_with_report_ref" ? "分段计算 + 报告参考" : "所选分段计算")
    : (dqSource === "matched_drive_report" ? "주행 리포트 매칭" : dqSource === "segment_computed_with_report_ref" ? "선택 구간 산출 (리포트 참고)" : "선택 세그먼트 품질 산출");

  const driveQuality = {
    source: dqSource,
    sourceLabel,
    reportId: ref.report_id || dqRaw?.matchedReport?.report_id || "",
    timeRangeLabel: ref.time_range_label || dqRaw?.matchedReport?.time_range_label || "",
    distanceKm: Number(ref.distance_km ?? 0),
    durationText: String(ref.duration_text || (stats.durationSec ? `${stats.durationSec}s` : "-")),
    score: overallScore,
    grade: overallGrade,
    longScore,
    latScore,
    ratios: {
      autoPct: Number(refRatios.auto_pct ?? 0),
      steerPct: Number(refRatios.steer_pct ?? 0),
      pedalPct: Number(refRatios.pedal_pct ?? 0),
    },
    hardBrakes: {
      totalCount: totalHb,
      autoCount: autoHb,
      manualCount: manualHb,
      autoPeakDecel: Number(refHb.auto_peak_decel ?? 0),
      manualPeakDecel: Number(refHb.manual_peak_decel ?? 0),
    },
    controlPrecision: cp,
    deductions: Array.isArray(ref.deductions) ? ref.deductions : [],
    modelHealth: mh,
    sampledSegments: dqRaw?.sampledSegments || telemetryData?.sampledSegmentCount || telemetryData?.segmentCount || 1,
    totalSegments: dqRaw?.totalSegments || telemetryData?.segmentCount || 1,
  };

  // Build Longitudinal Review
  const longStatus = la?.status || _statusFromScore(longScore);
  const longFindings = Array.isArray(la?.findings) ? la.findings : [];
  const lsf = la?.lowSpeedFollow || {};
  const longMaxTgt = la?.maxTargetAccel ?? stats.maxTargetAccel ?? 0;
  const longMinAcc = la?.minAccel ?? stats.minAccel ?? 0;
  const openSurge = la?.openRoadSurgeCount ?? 0;
  const catchSurge = la?.catchupSurgeCount ?? 0;

  const longStrengths = [];
  const longImprovements = [];
  if (longFindings.length === 0 && longScore >= 85) {
    longStrengths.push(
      lang === "en" ? `Low longitudinal jerk (${longJerk.toFixed(2)} m/s³) and stable speed tracking.`
        : lang === "zh" ? `纵向加加速度较低 (${longJerk.toFixed(2)} m/s³)，加减速平顺稳定。`
        : `가감속 변화(Jerk ${longJerk.toFixed(2)})가 낮고 종방향 속도 추종이 안정적입니다.`
    );
  }
  if (autoHb === 0) {
    longStrengths.push(
      lang === "en" ? "No automated hard-brake events (≤ -2.8 m/s²) detected."
        : lang === "zh" ? "未检测到自动紧急制动事件 (≤ -2.8 m/s²)。"
        : "자동주행 급정거(≤ -2.8 m/s²)가 발생하지 않았습니다."
    );
  }
  if (longFindings.includes("open_road_surge")) {
    longImprovements.push(
      lang === "en" ? `Open-road / far-lead surge peaks detected (${openSurge} events, p95 accel ${Number(la?.aEgoP95 ?? 0).toFixed(2)} m/s²).`
        : lang === "zh" ? `空旷路段或远距跟车出现急加速峰值 (${openSurge}次)。`
        : `선행차 없음/원거리 가속 구간에서 급가속(${openSurge}회, p95 ${Number(la?.aEgoP95 ?? 0).toFixed(2)}m/s²)이 관찰되었습니다.`
    );
  }
  if (longFindings.includes("catchup_accel_spike") || longMaxTgt > 1.6) {
    longImprovements.push(
      lang === "en" ? `Catch-up acceleration spike up to ${Number(longMaxTgt).toFixed(2)} m/s² when closing gap.`
        : lang === "zh" ? `跟车加速追近阶段目标加速度偏高 (最高 ${Number(longMaxTgt).toFixed(2)} m/s²)。`
        : `선행차 추종 가속 시 목표 가속도가 최대 ${Number(longMaxTgt).toFixed(2)} m/s²까지 상승했습니다.`
    );
  }
  if (longFindings.includes("harsh_decel") || autoHb > 0 || longMinAcc < -2.2) {
    longImprovements.push(
      lang === "en" ? `Strong deceleration (${Number(longMinAcc).toFixed(2)} m/s²) / auto hard brakes (${autoHb}).`
        : lang === "zh" ? `出现较强减速度 (${Number(longMinAcc).toFixed(2)} m/s²) 或自动急刹 (${autoHb}次)。`
        : `강한 감속(${Number(longMinAcc).toFixed(2)} m/s²) 또는 자동 급제동(${autoHb}회) 구간이 확인되었습니다.`
    );
  }
  if (longFindings.includes("low_speed_wide_gap")) {
    longImprovements.push(
      lang === "en" ? `Low-speed follow gap ran wide (${lsf.wideGapRatioPct ?? 0}% wider than desired distance, avg ${lsf.avgDRelM ?? 0}m).`
        : lang === "zh" ? `低速跟车间距偏大 (偏宽比例 ${lsf.wideGapRatioPct ?? 0}%，均值 ${lsf.avgDRelM ?? 0}m)。`
        : `저속 추종 차간거리가 목표 대비 넓게 유지되는 경향(${lsf.wideGapRatioPct ?? 0}%, 평균 ${lsf.avgDRelM ?? 0}m)이 있습니다.`
    );
  }
  if (longFindings.includes("curve_speed_mismatch")) {
    longImprovements.push(
      lang === "en" ? `Curve deceleration mismatch (${la?.curveSpeedMismatchCount ?? 0} frames) — check TurnSpeedControlMode.`
        : lang === "zh" ? `弯道减速未充分触发 (${la?.curveSpeedMismatchCount ?? 0} 帧) — 请检查 TurnSpeedControlMode。`
        : `코너 감속 미반영(${la?.curveSpeedMismatchCount ?? 0}회)이 감지되어 TurnSpeedControlMode 점검이 필요합니다.`
    );
  }
  if (cp?.has_data) {
    const cpLong = cp.longitudinal || {};
    const cpLead = cp.lead_follow || {};
    if (Number(cpLong.two_stage_stop_count || 0) >= 1) {
      longImprovements.push(
        lang === "en" ? `Two-stage stop events detected (${cpLong.two_stage_stop_count} times).`
          : lang === "zh" ? `检测到二段刹停 (${cpLong.two_stage_stop_count} 次)。`
          : `정차 직전 재감속(2단 정지)이 ${cpLong.two_stage_stop_count}회 감지되었습니다.`
      );
    }
    if (Number(cpLead.decel_reaction_avg_s || 0) >= 0.70) {
      longImprovements.push(
        lang === "en" ? `Slow lead deceleration reaction (${Number(cpLead.decel_reaction_avg_s).toFixed(2)}s avg).`
          : lang === "zh" ? `前车减速响应偏慢 (均值 ${Number(cpLead.decel_reaction_avg_s).toFixed(2)}s)。`
          : `선행차 감속 반응 지연이 평균 ${Number(cpLead.decel_reaction_avg_s).toFixed(2)}초로 다소 느립니다.`
      );
    }
    if (Number(cpLong.accel_track_err_rms || 0) >= 0.45) {
      longImprovements.push(
        lang === "en" ? `Acceleration tracking error RMS is elevated (${Number(cpLong.accel_track_err_rms).toFixed(2)} m/s²).`
          : lang === "zh" ? `加速跟踪误差 RMS 偏高 (${Number(cpLong.accel_track_err_rms).toFixed(2)} m/s²)。`
          : `목표 대비 실제 가속 추종 오차(RMS ${Number(cpLong.accel_track_err_rms).toFixed(2)} m/s²)가 다소 큽니다.`
      );
    }
  }

  const longitudinalReview = {
    status: longStatus,
    statusLabel: _statusLabel(longStatus, lang),
    score: longScore,
    controlMode: isCarrotOp1 ? "op1_hybrid" : "carrot",
    controlModeLabel: modeLabel,
    headline: lang === "en"
      ? `${modeLabel} Longitudinal Score ${longScore} (${_statusLabel(longStatus, lang)}) · Jerk ${longJerk.toFixed(2)} m/s³`
      : lang === "zh"
      ? `${modeLabel} 纵向评分 ${longScore}分 (${_statusLabel(longStatus, lang)}) · Jerk ${longJerk.toFixed(2)} m/s³`
      : `${modeLabel} 종방향 점수 ${longScore}점 (${_statusLabel(longStatus, lang)}) · Jerk ${longJerk.toFixed(2)} m/s³`,
    details: lang === "en"
      ? `Peak target accel ${Number(longMaxTgt).toFixed(2)} m/s², min accel ${Number(longMinAcc).toFixed(2)} m/s², open-road/catch-up surges ${openSurge + catchSurge}, auto hard brakes ${autoHb}.`
      : lang === "zh"
      ? `峰值目标加速度 ${Number(longMaxTgt).toFixed(2)} m/s²，最小减速度 ${Number(longMinAcc).toFixed(2)} m/s²，急加速 ${openSurge + catchSurge}次，自动急刹 ${autoHb}次。`
      : `목표가속 피크 ${Number(longMaxTgt).toFixed(2)} m/s², 최대 감속 ${Number(longMinAcc).toFixed(2)} m/s², 급가속 구간(오픈로드 ${openSurge} / 추종 ${catchSurge}회), 자동 급정거 ${autoHb}회.`,
    metrics: [
      { label: lang === "en" ? "Long Score" : lang === "zh" ? "纵向评分" : "종방향 점수", value: `${longScore}` },
      { label: "Jerk RMS", value: `${longJerk.toFixed(2)} m/s³` },
      { label: lang === "en" ? "Peak Acc/Dec" : lang === "zh" ? "加/减速峰值" : "가/감속 피크", value: `${Number(longMaxTgt).toFixed(2)} / ${Number(longMinAcc).toFixed(2)}` },
      { label: lang === "en" ? "Surge / HB" : lang === "zh" ? "急加速 / 急刹" : "급가속 / 급정거", value: `${openSurge + catchSurge} / ${autoHb}` },
    ],
    strengths: longStrengths,
    improvements: longImprovements,
  };

  // Build Lateral Review
  const latStatus = lat?.status || _statusFromScore(latScore);
  const latFindings = Array.isArray(lat?.findings) ? lat.findings : [];
  const steerType = lat?.steerControlType && lat.steerControlType !== "unknown" ? lat.steerControlType : "torque";
  const curveErrP95 = Number(lat?.curveSteerErrP95Deg ?? 0);
  const curveSatPct = Number(lat?.curveSaturationRatePct ?? 0);
  const laneMean = Number(lat?.laneCenterOffsetMeanM ?? 0);

  const latStrengths = [];
  const latImprovements = [];
  if (latFindings.length === 0 && latScore >= 85) {
    latStrengths.push(
      lang === "en" ? `Balanced lateral acceleration (RMS ${latRms.toFixed(2)} m/s², peak ${latPeak.toFixed(2)} m/s²) and steady lane centering.`
        : lang === "zh" ? `横向加速度均衡 (RMS ${latRms.toFixed(2)} m/s²，峰值 ${latPeak.toFixed(2)} m/s²)，车道居中稳定。`
        : `횡가속도(RMS ${latRms.toFixed(2)}, 피크 ${latPeak.toFixed(2)} m/s²)가 안정적이며 차선 추종 균형이 양호합니다.`
    );
  }
  if (curveSatPct < 8.0) {
    latStrengths.push(
      lang === "en" ? `Low curve steering saturation (${curveSatPct.toFixed(1)}%).`
        : lang === "zh" ? `弯道转向饱和率较低 (${curveSatPct.toFixed(1)}%)。`
        : `코너 조향 포화율(${curveSatPct.toFixed(1)}%)이 낮아 조향 여유가 충분합니다.`
    );
  }
  if (latFindings.includes("high_steer_tracking_error")) {
    latImprovements.push(
      lang === "en" ? `Curve steering error p95 reached ${curveErrP95.toFixed(1)}° (all p95 ${Number(lat?.steerErrP95Deg ?? 0).toFixed(1)}°).`
        : lang === "zh" ? `弯道转向角误差 p95 达 ${curveErrP95.toFixed(1)}°。`
        : `코너 조향 추종 오차 p95가 ${curveErrP95.toFixed(1)}°(전체 ${Number(lat?.steerErrP95Deg ?? 0).toFixed(1)}°)로 다소 높습니다.`
    );
  }
  if (latFindings.includes("curve_steer_saturation")) {
    latImprovements.push(
      lang === "en" ? `Steering torque saturated in ${curveSatPct.toFixed(1)}% of active curves.`
        : lang === "zh" ? `弯道转向输出饱和率达 ${curveSatPct.toFixed(1)}%。`
        : `커브 주행 중 조향 토크/조향각 포화(${curveSatPct.toFixed(1)}%)가 발생해 차선 바깥 밀림 위험이 있습니다.`
    );
  }
  if (latFindings.includes("lane_center_bias")) {
    const dir = laneMean > 0
      ? (lang === "en" ? "left" : lang === "zh" ? "偏左" : "좌측")
      : (lang === "en" ? "right" : lang === "zh" ? "偏右" : "우측");
    latImprovements.push(
      lang === "en" ? `Lane center offset averaged ${Math.abs(laneMean).toFixed(2)}m (${dir}).`
        : lang === "zh" ? `车道居中偏移均值 ${Math.abs(laneMean).toFixed(2)}m (${dir})。`
        : `차선 중앙 대비 평균 ${Math.abs(laneMean).toFixed(2)}m(${dir}) 치우침이 관측되었습니다.`
    );
  }
  if (latFindings.includes("driver_steer_override")) {
    latImprovements.push(
      lang === "en" ? `Driver manual steering corrections occurred ${lat?.steerOverrideCount ?? 0} times (${lat?.curveSteerOverrideCount ?? 0} in curves).`
        : lang === "zh" ? `检测到驾驶员手动转向修正 ${lat?.steerOverrideCount ?? 0} 次 (弯道 ${lat?.curveSteerOverrideCount ?? 0} 次)。`
        : `운전자 조향 수동 개입 ${lat?.steerOverrideCount ?? 0}회(커브 ${lat?.curveSteerOverrideCount ?? 0}회)가 발생했습니다.`
    );
  }
  if (cp?.has_data) {
    const cpLat = cp.lateral || {};
    if (Number(cpLat.curve_lat_err_rms || 0) >= 0.30) {
      latImprovements.push(
        lang === "en" ? `Corner lateral accel tracking error RMS is high (${Number(cpLat.curve_lat_err_rms).toFixed(2)} m/s²).`
          : lang === "zh" ? `弯道横向加速度跟踪误差 RMS 偏高 (${Number(cpLat.curve_lat_err_rms).toFixed(2)} m/s²)。`
          : `코너 횡가속도 추종 오차(RMS ${Number(cpLat.curve_lat_err_rms).toFixed(2)} m/s²)가 다소 큽니다.`
      );
    }
    if (Number(cpLat.saturation_pct || 0) >= 8.0) {
      latImprovements.push(
        lang === "en" ? `Steering torque saturated for ${Number(cpLat.saturation_pct).toFixed(1)}% of active time.`
          : lang === "zh" ? `转向扭矩饱和占比达 ${Number(cpLat.saturation_pct).toFixed(1)}%。`
          : `조향 토크 포화 비율(${Number(cpLat.saturation_pct).toFixed(1)}%)이 높습니다.`
      );
    }
    if (Number(cpLat.oscillation_count || 0) >= 2) {
      latImprovements.push(
        lang === "en" ? `Corner steering oscillation detected (${cpLat.oscillation_count} events).`
          : lang === "zh" ? `检测到弯道转向振荡 (${cpLat.oscillation_count} 次)。`
          : `코너 조향 진동(헌팅)이 ${cpLat.oscillation_count}회 감지되었습니다.`
      );
    }
  }

  const lateralReview = {
    status: latStatus,
    statusLabel: _statusLabel(latStatus, lang),
    score: latScore,
    steerControlType: steerType,
    headline: lang === "en"
      ? `Lateral Score ${latScore} (${_statusLabel(latStatus, lang)}) · Lat Accel Peak ${latPeak.toFixed(2)} m/s²`
      : lang === "zh"
      ? `横向评分 ${latScore}分 (${_statusLabel(latStatus, lang)}) · 横向加速度峰值 ${latPeak.toFixed(2)} m/s²`
      : `횡방향 점수 ${latScore}점 (${_statusLabel(latStatus, lang)}) · 횡가속 피크 ${latPeak.toFixed(2)} m/s²`,
    details: lang === "en"
      ? `Steer type ${steerType}, curve error p95 ${curveErrP95.toFixed(1)}°, curve saturation ${curveSatPct.toFixed(1)}%, lane offset ${laneMean.toFixed(2)}m.`
      : lang === "zh"
      ? `转向方式 ${steerType}，弯道误差 p95 ${curveErrP95.toFixed(1)}°，弯道饱和率 ${curveSatPct.toFixed(1)}%，车道偏移 ${laneMean.toFixed(2)}m。`
      : `제어방식 ${steerType}, 코너 오차 p95 ${curveErrP95.toFixed(1)}°, 코너 포화율 ${curveSatPct.toFixed(1)}%, 차선 오프셋 ${laneMean.toFixed(2)}m.`,
    metrics: [
      { label: lang === "en" ? "Lat Score" : lang === "zh" ? "横向评分" : "횡방향 점수", value: `${latScore}` },
      { label: lang === "en" ? "Lat Peak/RMS" : lang === "zh" ? "横加峰值/RMS" : "횡가속 피크/RMS", value: `${latPeak.toFixed(2)} / ${latRms.toFixed(2)}` },
      { label: lang === "en" ? "Curve Err p95" : lang === "zh" ? "弯道误差 p95" : "코너 오차 p95", value: `${curveErrP95.toFixed(1)}°` },
      { label: lang === "en" ? "Curve Sat" : lang === "zh" ? "弯道饱和" : "코너 포화율", value: `${curveSatPct.toFixed(1)}%` },
    ],
    strengths: latStrengths,
    improvements: latImprovements,
  };

  return { driveQuality, longitudinalReview, lateralReview };
}

function _pushUniqueParam(list, paramObj) {
  if (!paramObj || !paramObj.name) return;
  if (list.some((item) => item.name === paramObj.name)) return;
  list.push(paramObj);
}

function _appendFindingBasedParams(recommendedParams, telemetryData, currentParams, lang) {
  const la = telemetryData?.longitudinalAnalysis || {};
  const lat = telemetryData?.lateralAnalysis || {};
  const longFindings = Array.isArray(la.findings) ? la.findings : [];
  const latFindings = Array.isArray(lat.findings) ? lat.findings : [];
  const isOp1 = String(currentParams.LongitudinalControlMode ?? "0").trim() === "1" || la.controlMode === "op1_hybrid";

  if (!isOp1) {
    if (longFindings.includes("catchup_accel_spike")) {
      _pushUniqueParam(recommendedParams, {
        name: "CruiseMaxVals1",
        current: String(currentParams.CruiseMaxVals1 ?? "145"),
        recommended: String(Math.max(120, Math.min(145, Number(currentParams.CruiseMaxVals1 ?? 160) - 15))),
        reason: lang === "en"
          ? "Caps low-speed catch-up acceleration ceiling to prevent jerky lead-following surges."
          : lang === "zh"
          ? "适度下调低速追车加速度上限，抑制跟车窜车顿挫。"
          : "저속 추종 구간 가속도 상한을 낮추어 선행차 캐치업 시 급가속 충격을 완화합니다.",
      });
      _pushUniqueParam(recommendedParams, {
        name: "DynamicTFollow",
        current: String(currentParams.DynamicTFollow ?? "12"),
        recommended: String(Math.max(0, Math.min(12, Number(currentParams.DynamicTFollow ?? 20) - 8))),
        reason: lang === "en"
          ? "Reduces aggressive dynamic follow compression when lead car accelerates."
          : lang === "zh"
          ? "减少前车加速时动态跟车距收缩幅度。"
          : "선행차 가속 시 목표 차간거리가 과도하게 줄어드는 현상을 억제합니다.",
      });
    }
    if (longFindings.includes("open_road_surge")) {
      const cur40 = Number(currentParams.CruiseMaxVals2 ?? 130);
      const cur60 = Number(currentParams.CruiseMaxVals3 ?? 115);
      _pushUniqueParam(recommendedParams, {
        name: "CruiseMaxVals2",
        current: String(cur40),
        recommended: String(Math.max(95, Math.min(115, cur40 - 15))),
        reason: lang === "en"
          ? "Softens 40 km/h open-road / far-lead acceleration ceiling to suppress free-road surges."
          : lang === "zh"
          ? "适度下调 40 km/h 空旷/远距加速上限，抑制无前车急加速冲击。"
          : "선행차 없음/원거리 가속 구간(40km/h 대역)의 급가속을 억제하도록 가속 상한을 낮춥니다.",
      });
      _pushUniqueParam(recommendedParams, {
        name: "CruiseMaxVals3",
        current: String(cur60),
        recommended: String(Math.max(85, Math.min(100, cur60 - 10))),
        reason: lang === "en"
          ? "Limits 60 km/h acceleration slope for calmer cruise speed recovery."
          : lang === "zh"
          ? "限制 60 km/h 加速度斜率，使提速恢复更柔和。"
          : "60km/h 중속 회복 구간 가속 기울기를 완만하게 다듬습니다.",
      });
    }
    if (longFindings.includes("harsh_decel")) {
      _pushUniqueParam(recommendedParams, {
        name: "StopDistanceCarrot",
        current: String(currentParams.StopDistanceCarrot ?? "450"),
        recommended: String(Math.max(460, Number(currentParams.StopDistanceCarrot ?? 450) + 20)),
        reason: lang === "en"
          ? "Adds stopping distance margin for earlier, softer braking before stopped vehicles."
          : lang === "zh"
          ? "增加停车缓冲距离，促使车辆提前柔和减速。"
          : "정차 여유 거리를 확보하여 급감속/급정거 빈도를 줄입니다.",
      });
    }
    if (longFindings.includes("low_speed_wide_gap")) {
      const curGap1 = Number(currentParams.TFollowGap1 ?? 110);
      _pushUniqueParam(recommendedParams, {
        name: "TFollowGap1",
        current: String(curGap1),
        recommended: String(Math.max(95, curGap1 - 10)),
        reason: lang === "en"
          ? "Tightens low-speed base time gap slightly to avoid falling too far behind in traffic."
          : lang === "zh"
          ? "适度缩小低速基础跟车时距，防止拥堵路段拉大车距。"
          : "저속 정체 구간에서 차간거리가 너무 벌어지지 않도록 기본 차간 시거리를 소폭 단축합니다.",
      });
    }
  } else if (longFindings.length > 0) {
    const curPers = Number(currentParams.LongitudinalPersonality ?? 1);
    const targetPers = longFindings.includes("low_speed_wide_gap")
      ? Math.max(0, curPers - 1)
      : Math.min(2, curPers + 1);
    if (targetPers !== curPers) {
      _pushUniqueParam(recommendedParams, {
        name: "LongitudinalPersonality",
        current: String(curPers),
        recommended: String(targetPers),
        reason: lang === "en"
          ? "In OP 1.0 hybrid mode, Carrot-only longitudinal params are bypassed; adjust LongitudinalPersonality instead."
          : lang === "zh"
          ? "OP 1.0 混合模式下 Carrot 专属纵向参数不生效，请通过 LongitudinalPersonality 调节跟车倾向。"
          : "OP 1.0 순정(하이브리드) 모드에서는 Carrot 전용 가속 상한 대신 LongitudinalPersonality로 가감속·차간 성향을 조절합니다.",
      });
    }
  }

  if (longFindings.includes("curve_speed_mismatch") && Number(currentParams.TurnSpeedControlMode) === 3) {
    _pushUniqueParam(recommendedParams, {
      name: "TurnSpeedControlMode",
      current: "3",
      recommended: "2",
      reason: lang === "en"
        ? "Mode 3 ignores camera vision curve deceleration; switch to 2 (Vision + Route) for safer curve entry speeds."
        : lang === "zh"
        ? "模式 3 会禁用视觉弯道减速；切换为 2 (视觉+导航) 可保障入弯前平稳减速。"
        : "TurnSpeedControlMode 3(경로 전용)은 비전 커브 감속(vturn)을 제외하므로 2(비전+경로)로 전환해 코너 진입 감속을 활성화합니다.",
    });
  }

  const isAngleSteer = String(lat.steerControlType || "").toLowerCase() === "angle";

  if (latFindings.includes("high_steer_tracking_error") || latFindings.includes("curve_steer_saturation")) {
    if (isAngleSteer) {
      const curRatioRate = Number(currentParams.SteerRatioRate ?? 100);
      _pushUniqueParam(recommendedParams, {
        name: "SteerRatioRate",
        current: String(curRatioRate),
        recommended: String(Math.max(92, curRatioRate - 2)),
        reason: lang === "en"
          ? "In angle-steering vehicles, slightly lowers SteerRatioRate to sharpen curve angle response without using torque-only parameters."
          : lang === "zh"
          ? "角度转向车型中微调 SteerRatioRate 以提升弯道转向角响应（不使用力矩专属参数）。"
          : "조향각 제어(angle) 차량이므로 토크 전용 파라미터 대신 SteerRatioRate를 소폭 낮춰 코너 조향각 추종 반응을 개선합니다.",
      });
    } else {
      const curAccelFactor = Number(currentParams.LateralTorqueAccelFactor ?? 2500);
      _pushUniqueParam(recommendedParams, {
        name: "LateralTorqueAccelFactor",
        current: String(curAccelFactor),
        recommended: String(Math.min(3500, curAccelFactor + 150)),
        reason: lang === "en"
          ? "Boosts lateral acceleration feedforward torque to cut curve tracking error and outer push."
          : lang === "zh"
          ? "增强横向加速度前馈力矩，降低弯道轨迹偏差与外推现象。"
          : "코너 조향 추종 오차·포화를 줄이기 위해 횡가속 토크 피드포워드를 보강합니다.",
      });
    }
  }
  if (latFindings.includes("high_lat_accel_peak") && [1, 2].includes(Number(currentParams.TurnSpeedControlMode))) {
    const curCurveFactor = Number(currentParams.AutoCurveSpeedFactor ?? 100);
    _pushUniqueParam(recommendedParams, {
      name: "AutoCurveSpeedFactor",
      current: String(curCurveFactor),
      recommended: String(Math.max(80, curCurveFactor - 5)),
      reason: lang === "en"
        ? "Reduces curve target speed slightly to calm high lateral acceleration peaks in corners."
        : lang === "zh"
        ? "微调弯道目标车速系数，降低弯道横向加速度峰值。"
        : "코너 횡가속 피크를 완화하고 안정적인 선회 속도를 확보하기 위해 AutoCurveSpeedFactor를 소폭 낮춥니다.",
    });
  }
  if (latFindings.includes("lane_center_bias") || latFindings.includes("driver_steer_override") || (isAngleSteer && latFindings.includes("high_steer_tracking_error"))) {
    const curDelay = Number(currentParams.SteerActuatorDelay ?? 30);
    _pushUniqueParam(recommendedParams, {
      name: "SteerActuatorDelay",
      current: String(curDelay),
      recommended: String(Math.max(10, curDelay - 3)),
      reason: lang === "en"
        ? "Shortens steering actuator phase delay compensation to sharpen lane centering."
        : lang === "zh"
        ? "微调转向执行器延迟补偿，提高车道居中响应速度。"
        : "차선 치우침과 수동 조향 개입을 줄이기 위해 조향 지연 보정을 소폭 단축합니다.",
    });
  }
}

function analyzeWithBuiltinEngine(telemetryData, userIssueText, options = {}) {
  const lang = getActiveLanguage(options);
  const includeOverrides = options.includeDriverOverride !== undefined
    ? Boolean(options.includeDriverOverride)
    : Boolean(telemetryData?.stats?.driverOverrides?.included);
  const stats = telemetryData.stats || {};
  const currentParams = telemetryData.currentParams || {};
  const issue = (userIssueText || "").trim();
  const overrides = stats.driverOverrides || {};
  const evaluation = buildComprehensiveEvaluation(telemetryData, { lang, includeOverrides });

  const recommendedParams = [];
  let summary = "";
  let rootCause = "";

  const hasBrakeOverride = includeOverrides && (overrides.brake || 0) > 0;
  const hasGasOverride = includeOverrides && (overrides.gas || 0) > 0;
  const hasSteerOverride = includeOverrides && (overrides.steer || 0) > 0;
  const hasStructuredDiagnostics = Boolean(
    telemetryData?.driveReportQuality || telemetryData?.longitudinalAnalysis || telemetryData?.lateralAnalysis
  );
  const forceComprehensive = !issue && hasStructuredDiagnostics;

  const isCatchupHarsh = !forceComprehensive && (issue.includes("급가속") || issue.includes("캐치업") || issue.includes("surge") || issue.includes("catch-up") || issue.includes("窜车") || stats.maxTargetAccel > 1.6 || (hasBrakeOverride && !issue));
  const isDepartureLag = !forceComprehensive && (issue.includes("느림") || issue.includes("굼뜸") || issue.includes("지연") || issue.includes("sluggish") || issue.includes("takeoff") || issue.includes("迟缓") || (hasGasOverride && !isCatchupHarsh));
  const isBrakeHarsh = !forceComprehensive && (issue.includes("급브레이크") || issue.includes("감속") || issue.includes("울컥") || issue.includes("braking") || issue.includes("decel") || issue.includes("shock") || issue.includes("顿挫") || stats.minAccel < -2.2);
  const isStraightDrift = !forceComprehensive && (issue.includes("직선") || issue.includes("털림") || issue.includes("흔들림") || issue.includes("straight") || issue.includes("wandering") || issue.includes("fishtail") || issue.includes("直线") || issue.includes("跑偏") || (hasSteerOverride && !issue));
  const isCurveDrift = !forceComprehensive && (issue.includes("곡선") || issue.includes("커브") || issue.includes("밀림") || issue.includes("curve") || issue.includes("steer") || issue.includes("弯道"));

  if (isCatchupHarsh) {
    if (lang === "en") {
      summary = "Cruise acceleration ceiling and DynamicTFollow relaxation tuning to suppress aggressive catch-up surges";
      rootCause = `During lead vehicle acceleration, DynamicTFollow and low-speed acceleration limits (${currentParams.CruiseMaxVals1 ?? 200}) caused peak target acceleration to surge up to ${stats.maxTargetAccel?.toFixed(2) || "1.98"} m/s².${hasBrakeOverride ? ` Confirmed ${overrides.brake} driver manual brake interventions triggered by excessive automated surges.` : ""}`;
      recommendedParams.push({
        name: "CruiseMaxVals1",
        current: String(currentParams.CruiseMaxVals1 ?? "200"),
        recommended: "145",
        reason: "Lowers 10 km/h acceleration ceiling to 1.45 m/s² to prevent sudden surge shocks when following lead vehicles.",
      });
      recommendedParams.push({
        name: "DynamicTFollow",
        current: String(currentParams.DynamicTFollow ?? "30"),
        recommended: "12",
        reason: "Prevents target follow distance from collapsing too aggressively during lead car acceleration.",
      });
      recommendedParams.push({
        name: "AChangeCostStarting",
        current: String(currentParams.AChangeCostStarting ?? "10"),
        recommended: "20",
        reason: "Smoothens departure acceleration rise slope to improve takeoff ride comfort.",
      });
    } else if (lang === "zh") {
      summary = "调低巡航加速度上限与放宽 DynamicTFollow 以抑制前车起步跟车急加速窜车调校";
      rootCause = `前车加速时，DynamicTFollow 和低速加速上限 (${currentParams.CruiseMaxVals1 ?? 200}) 导致瞬间目标加速度飙升至 ${stats.maxTargetAccel?.toFixed(2) || "1.98"} m/s²。${hasBrakeOverride ? ` 检测到驾驶员因自动加速过急而实施了 ${overrides.brake} 次手动刹车接管。` : ""}`;
      recommendedParams.push({
        name: "CruiseMaxVals1",
        current: String(currentParams.CruiseMaxVals1 ?? "200"),
        recommended: "145",
        reason: "将 10km/h 低速加速上限限制在 1.45 m/s²，避免跟车起步时突兀窜车。",
      });
      recommendedParams.push({
        name: "DynamicTFollow",
        current: String(currentParams.DynamicTFollow ?? "30"),
        recommended: "12",
        reason: "抑制前车加速时目标跟车距离骤缩，保持平顺稳定的跟车过渡。",
      });
      recommendedParams.push({
        name: "AChangeCostStarting",
        current: String(currentParams.AChangeCostStarting ?? "10"),
        recommended: "20",
        reason: "平滑起步加速度爬升斜率，大幅提升起步乘坐舒适感。",
      });
    } else {
      summary = "선행차 출발 및 캐치업 시 급가속 충격 억제를 위한 크루즈 가속도 상한 및 DynamicTFollow 완화 튜닝";
      rootCause = `선행차 가속 시 DynamicTFollow 및 저속 가속 상한(${currentParams.CruiseMaxVals1 ?? 200})으로 인해 순간 목표 가속도(최대 ${stats.maxTargetAccel?.toFixed(2) || "1.98"} m/s²)가 높게 솟구쳤습니다.${hasBrakeOverride ? ` 과도한 가속으로 인한 운전자 브레이크 수동 개입이 ${overrides.brake}회 확인되었습니다.` : ""}`;
      recommendedParams.push({
        name: "CruiseMaxVals1",
        current: String(currentParams.CruiseMaxVals1 ?? "200"),
        recommended: "145",
        reason: "10km/h 저속 가속 상한을 1.45 m/s²로 낮추어 선행차 추종 시 급격한 튀어나감 충격을 방지합니다.",
      });
      recommendedParams.push({
        name: "DynamicTFollow",
        current: String(currentParams.DynamicTFollow ?? "30"),
        recommended: "12",
        reason: "선행차가 가속할 때 차간거리 목표가 급격히 단축되며 가속 페널티가 완화되는 현상을 억제합니다.",
      });
      recommendedParams.push({
        name: "AChangeCostStarting",
        current: String(currentParams.AChangeCostStarting ?? "10"),
        recommended: "20",
        reason: "정차 후 출발 시 가속도 상승 기울기를 완만하게 스무딩하여 승차감을 향상합니다.",
      });
    }

  } else if (isDepartureLag) {
    if (lang === "en") {
      summary = "Takeoff responsiveness improvement and initial departure acceleration torque enhancement tuning";
      rootCause = `Departure acceleration cost limits and initial acceleration limits caused noticeable departure lag and widened gap behind lead vehicle.${hasGasOverride ? ` Detected ${overrides.gas} driver manual gas pedal interventions due to sluggish automated departure.` : ""}`;
      recommendedParams.push({
        name: "CruiseMaxVals0",
        current: String(currentParams.CruiseMaxVals0 ?? "160"),
        recommended: "180",
        reason: "Provides higher initial acceleration limit from 0 km/h standstill to ensure prompt departure reaction.",
      });
      recommendedParams.push({
        name: "DynamicTFollow",
        current: String(currentParams.DynamicTFollow ?? "10"),
        recommended: "20",
        reason: "Moderately tightens target follow distance during lead acceleration to assist quick catch-up.",
      });
      recommendedParams.push({
        name: "AChangeCostStarting",
        current: String(currentParams.AChangeCostStarting ?? "20"),
        recommended: "10",
        reason: "Reduces takeoff jerk limitation delay for immediate departure engagement.",
      });
    } else if (lang === "zh") {
      summary = "提升红灯停靠后前车起步响应性与初始加速扭矩优化调校";
      rootCause = `起步初始加速上限及加减速成本限制导致前车起步后自车起步延迟并拉大车距。${hasGasOverride ? ` 检测到驾驶员因起步过慢而实施了 ${overrides.gas} 次油门手动接管。` : ""}`;
      recommendedParams.push({
        name: "CruiseMaxVals0",
        current: String(currentParams.CruiseMaxVals0 ?? "160"),
        recommended: "180",
        reason: "确保 0km/h 停车起步时的初始加速度上限，实现敏捷起步反应。",
      });
      recommendedParams.push({
        name: "DynamicTFollow",
        current: String(currentParams.DynamicTFollow ?? "10"),
        recommended: "20",
        reason: "在前车起步加速时适度收窄目标间距，辅助快速跟上车流。",
      });
      recommendedParams.push({
        name: "AChangeCostStarting",
        current: String(currentParams.AChangeCostStarting ?? "20"),
        recommended: "10",
        reason: "降低起步阶段的加速度延迟，实现迅速线性的起步跟随。",
      });
    } else {
      summary = "선행차 신호 대기 후 출발 반응성 개선 및 초기 가속 토크 향상 튜닝";
      rootCause = `출발 시 초기 가속 토크 상한과 가속 비용 제한으로 인해 선행차 출발 직후 차간 거리가 벌어지는 지연이 발생했습니다.${hasGasOverride ? ` 굼뜬 출발 반응으로 인한 운전자 가속페달 수동 개입이 ${overrides.gas}회 확인되었습니다.` : ""}`;
      recommendedParams.push({
        name: "CruiseMaxVals0",
        current: String(currentParams.CruiseMaxVals0 ?? "160"),
        recommended: "180",
        reason: "0km/h 정차 출발 시 초기 가속도 상한을 확보하여 신속한 출발 반응을 유도합니다.",
      });
      recommendedParams.push({
        name: "DynamicTFollow",
        current: String(currentParams.DynamicTFollow ?? "10"),
        recommended: "20",
        reason: "선행차 출발 가속 시 목표 거리를 적절히 좁혀 신속한 캐치업을 돕습니다.",
      });
      recommendedParams.push({
        name: "AChangeCostStarting",
        current: String(currentParams.AChangeCostStarting ?? "20"),
        recommended: "10",
        reason: "출발 시 가속도 상승 지연을 줄여 즉각적인 거동을 유도합니다.",
      });
    }

  } else if (isBrakeHarsh) {
    if (lang === "en") {
      summary = "Brake soft-landing and proactive deceleration buffer enhancement tuning for smooth stopping";
      rootCause = `During lead deceleration, strong peak deceleration (${stats.minAccel?.toFixed(2) || "-2.4"} m/s²) and aggressive stopping hold accel caused settle shock right before standstill.`;
      recommendedParams.push({
        name: "StoppingAccel",
        current: String(currentParams.StoppingAccel ?? "-40"),
        recommended: "-30",
        reason: "Relaxes final stopping hold deceleration to -0.30 m/s² to eliminate settle shudder upon stopping.",
      });
      recommendedParams.push({
        name: "StopDistanceCarrot",
        current: String(currentParams.StopDistanceCarrot ?? "450"),
        recommended: "500",
        reason: "Secures 5.0m stopping buffer to induce earlier, smoother soft-landing deceleration.",
      });
    } else if (lang === "zh") {
      summary = "前车减速与停靠软着陆刹车平顺性及提前减速缓冲优化调校";
      rootCause = `前车减速时最大减速度 (${stats.minAccel?.toFixed(2) || "-2.4"} m/s²) 较强，且停稳瞬间制动保持力度过大造成点头顿挫。`;
      recommendedParams.push({
        name: "StoppingAccel",
        current: String(currentParams.StoppingAccel ?? "-40"),
        recommended: "-30",
        reason: "将刹停前制动保持减速度放宽至 -0.30 m/s²，消除刹停瞬间顿挫。",
      });
      recommendedParams.push({
        name: "StopDistanceCarrot",
        current: String(currentParams.StopDistanceCarrot ?? "450"),
        recommended: "500",
        reason: "将停车目标缓冲距离扩展至 5.0m，引导系统更早实施柔和减速。",
      });
    } else {
      summary = "전방 감속 및 정차 시 브레이크 소프트랜딩 및 사전 감속 여유 확보 튜닝";
      rootCause = `전방 차량 감속 시 최소 가속도(${stats.minAccel?.toFixed(2) || "-2.4"} m/s²)가 강하게 걸리고 정차 직전 감속도 유지값이 컸습니다.`;
      recommendedParams.push({
        name: "StoppingAccel",
        current: String(currentParams.StoppingAccel ?? "-40"),
        recommended: "-30",
        reason: "정차 직전 유지 감속도를 완화(-0.30 m/s²)하여 정지 순간 덜컹거림을 줄입니다.",
      });
      recommendedParams.push({
        name: "StopDistanceCarrot",
        current: String(currentParams.StopDistanceCarrot ?? "450"),
        recommended: "500",
        reason: "정차 목표 거리를 5.0m로 넉넉하게 확보하여 조기 부드러운 감속을 유도합니다.",
      });
    }

  } else if (isStraightDrift || isCurveDrift) {
    if (lang === "en") {
      summary = isStraightDrift
        ? "Straight-line lane centering stability improvement and micro-oscillation suppression tuning"
        : "Curve tracking torque enhancement and outer lane drift prevention tuning";
      rootCause = `Steering tracking angle errors and lateral torque response delays were identified.${hasSteerOverride ? ` Verified ${overrides.steer} manual steering corrections applied by driver due to lane drift.` : ""}`;
      if (isStraightDrift) {
        recommendedParams.push({
          name: "LateralTorqueFriction",
          current: String(currentParams.LateralTorqueFriction ?? "0"),
          recommended: "100",
          reason: "Applies steering axis friction compensation to suppress straight-line micro-oscillations and jitter.",
        });
        recommendedParams.push({
          name: "SteerActuatorDelay",
          current: String(currentParams.SteerActuatorDelay ?? "30"),
          recommended: "25",
          reason: "Compensates for steering actuator delay to quickly center within the lane.",
        });
      } else {
        recommendedParams.push({
          name: "LateralTorqueAccelFactor",
          current: String(currentParams.LateralTorqueAccelFactor ?? "2500"),
          recommended: "2700",
          reason: "Increases lateral acceleration torque multiplier to prevent pushing wide in curves.",
        });
        recommendedParams.push({
          name: "SteerRatioRate",
          current: String(currentParams.SteerRatioRate ?? "100"),
          recommended: "98",
          reason: "Fine-tunes steering ratio rate to enhance curvature tracking responsiveness.",
        });
      }
    } else if (lang === "zh") {
      summary = isStraightDrift
        ? "直线车道居中稳定性提升与微幅摆动抑制调校"
        : "弯道循迹力矩增强与外侧推头抑制调校";
      rootCause = `检测到转向角跟踪偏差以及横向力矩响应延迟。${hasSteerOverride ? ` 确认驾驶员因车道偏离实施了 ${overrides.steer} 次手动转向修正接管。` : ""}`;
      if (isStraightDrift) {
        recommendedParams.push({
          name: "LateralTorqueFriction",
          current: String(currentParams.LateralTorqueFriction ?? "0"),
          recommended: "100",
          reason: "通过转向轴摩擦力补偿，消除直线行驶时的微幅晃动与蛇形摆动。",
        });
        recommendedParams.push({
          name: "SteerActuatorDelay",
          current: String(currentParams.SteerActuatorDelay ?? "30"),
          recommended: "25",
          reason: "校正转向执行器延迟时间，使车辆更迅速居中。",
        });
      } else {
        recommendedParams.push({
          name: "LateralTorqueAccelFactor",
          current: String(currentParams.LateralTorqueAccelFactor ?? "2500"),
          recommended: "2700",
          reason: "提高对应横向加速度的转向力矩比例系数，防止弯道向外推头。",
        });
        recommendedParams.push({
          name: "SteerRatioRate",
          current: String(currentParams.SteerRatioRate ?? "100"),
          recommended: "98",
          reason: "微调转向速比系数，增强弯道曲率跟踪敏捷性。",
        });
      }
    } else {
      summary = isStraightDrift
        ? "직선 도로 차선 중앙 유지 안정성 개선 및 미세 조향 털림 억제 튜닝"
        : "곡선로 커브 진입 시 차선 밀림 방지 및 곡률 추종 토크 보강 튜닝";
      rootCause = `조향각 오차가 발생하며 차선 중앙을 유지하지 못하고 토크 반응 지연 또는 피드포워드 게인 불균형이 확인되었습니다.${hasSteerOverride ? ` 차선 이탈/쏠림으로 인한 운전자 조향 수동 개입이 ${overrides.steer}회 확인되었습니다.` : ""}`;
      if (isStraightDrift) {
        recommendedParams.push({
          name: "LateralTorqueFriction",
          current: String(currentParams.LateralTorqueFriction ?? "0"),
          recommended: "100",
          reason: "직선 주행 시 조향축 마찰 보상을 통해 미세 진동 및 털림을 억제합니다.",
        });
        recommendedParams.push({
          name: "SteerActuatorDelay",
          current: String(currentParams.SteerActuatorDelay ?? "30"),
          recommended: "25",
          reason: "조향 액추에이터 반응 지연 시간을 보정하여 신속하게 차선 중앙을 잡습니다.",
        });
      } else {
        recommendedParams.push({
          name: "LateralTorqueAccelFactor",
          current: String(currentParams.LateralTorqueAccelFactor ?? "2500"),
          recommended: "2700",
          reason: "횡가속도에 대응하는 조향 토크 비례 계수를 높여 커브길 외측 밀림을 방지합니다.",
        });
        recommendedParams.push({
          name: "SteerRatioRate",
          current: String(currentParams.SteerRatioRate ?? "100"),
          recommended: "98",
          reason: "스티어링 반응 비율을 미세 단축하여 곡선로 추종성을 강화합니다.",
        });
        const tscm = Number(currentParams.TurnSpeedControlMode);
        if (tscm === 3) {
          recommendedParams.push({
            name: "TurnSpeedControlMode",
            current: "3",
            recommended: "1",
            reason: lang === "en"
              ? "TurnSpeedControlMode 3 disables camera vision curve deceleration. Switching to 1 enables vision curvature deceleration (vturn) before entering curves."
              : lang === "zh"
              ? "TurnSpeedControlMode 3 禁用了视觉弯道减速。切换为 1 可在入弯前启用视觉曲率减速 (vturn)。"
              : "현재 TurnSpeedControlMode가 3(경로 전용)으로 설정되어 비전 카메라 기반 커브 감속(vturn)이 비활성화되어 있습니다. 1(비전) 또는 2(비전+경로)로 변경하여 코너 진입 전 안전하게 감속하도록 설정합니다.",
          });
        }
      }
    }

  } else {
    // Default Comprehensive Analysis referencing Drive Report quality + Longitudinal + Lateral
    const segCount = telemetryData.segmentCount || 1;
    const { driveQuality, longitudinalReview, lateralReview } = evaluation;
    const hasStructuredDiagnostics = Boolean(telemetryData?.driveReportQuality || telemetryData?.longitudinalAnalysis || telemetryData?.lateralAnalysis);

    _appendFindingBasedParams(recommendedParams, telemetryData, currentParams, lang);

    if (lang === "en") {
      summary = hasStructuredDiagnostics
        ? `Comprehensive Longitudinal & Lateral Diagnosis (${segCount} segments · Drive Score ${driveQuality.score} Grade ${driveQuality.grade})`
        : `Comprehensive Driving Log Diagnosis Report for ${segCount} segments (Free Default Mode)`;
      rootCause = hasStructuredDiagnostics
        ? `Drive Report Reference (${driveQuality.sourceLabel}): Overall ${driveQuality.score} (Grade ${driveQuality.grade}), Longitudinal ${longitudinalReview.score}, Lateral ${lateralReview.score}. ${longitudinalReview.details} ${lateralReview.details}`
        : `Overall telemetry analysis: Peak target acceleration recorded at ${stats.maxTargetAccel?.toFixed(2) || "1.8"} m/s², peak deceleration at ${stats.minAccel?.toFixed(2) || "-2.0"} m/s². Recommending parameters for optimal smoothness and balance.`;
      if (recommendedParams.length === 0) {
        recommendedParams.push({
          name: "CruiseMaxVals1",
          current: String(currentParams.CruiseMaxVals1 ?? "200"),
          recommended: "145",
          reason: "Lowers 10 km/h acceleration ceiling to 1.45 m/s² to prevent sudden surge shocks when following lead vehicles.",
        });
        recommendedParams.push({
          name: "DynamicTFollow",
          current: String(currentParams.DynamicTFollow ?? "30"),
          recommended: "12",
          reason: "Prevents target follow distance from collapsing too aggressively during lead car acceleration.",
        });
      }
    } else if (lang === "zh") {
      summary = hasStructuredDiagnostics
        ? `纵横向综合控制诊断报告 (${segCount}个分段 · 驾驶质量 ${driveQuality.score}分 ${driveQuality.grade}级)`
        : `针对所选 ${segCount} 个分段的行车日志综合诊断报告 (默认免费模式)`;
      rootCause = hasStructuredDiagnostics
        ? `驾驶报告参考 (${driveQuality.sourceLabel}): 综合 ${driveQuality.score}分 (${driveQuality.grade}级)，纵向 ${longitudinalReview.score}分，横向 ${lateralReview.score}分。${longitudinalReview.details} ${lateralReview.details}`
        : `整体行车数据分析：最高目标加速度达 ${stats.maxTargetAccel?.toFixed(2) || "1.8"} m/s²，最大减速度为 ${stats.minAccel?.toFixed(2) || "-2.0"} m/s²。推荐优化加减速平衡与舒适度的关键参数。`;
      if (recommendedParams.length === 0) {
        recommendedParams.push({
          name: "CruiseMaxVals1",
          current: String(currentParams.CruiseMaxVals1 ?? "200"),
          recommended: "145",
          reason: "将 10km/h 低速加速上限限制在 1.45 m/s²，避免跟车起步时突兀窜车。",
        });
        recommendedParams.push({
          name: "DynamicTFollow",
          current: String(currentParams.DynamicTFollow ?? "30"),
          recommended: "12",
          reason: "抑制前车加速时目标跟车距离骤缩，保持平顺稳定的跟车过渡。",
        });
      }
    } else {
      summary = hasStructuredDiagnostics
        ? `종방향·횡방향 종합 주행 진단 리포트 (${segCount}개 세그먼트 · 주행품질 ${driveQuality.score}점 / ${driveQuality.grade}등급)`
        : `선택된 ${segCount}개 세그먼트 주행로그 종합 분석 리포트 (기본 무료 모드)`;
      rootCause = hasStructuredDiagnostics
        ? `주행 리포트 품질 기준 (${driveQuality.sourceLabel}): 종합 ${driveQuality.score}점(${driveQuality.grade}등급), 종방향 ${longitudinalReview.score}점, 횡방향 ${lateralReview.score}점. ${longitudinalReview.details} ${lateralReview.details}`
        : `전반적인 주행 상태 분석 결과: 최고 가속도 ${stats.maxTargetAccel?.toFixed(2) || "1.8"} m/s², 최대 감속도 ${stats.minAccel?.toFixed(2) || "-2.0"} m/s² 수준으로 기록되었습니다. 보다 부드러운 가감속 밸런스를 위한 파라미터를 추천합니다.`;
      if (recommendedParams.length === 0) {
        recommendedParams.push({
          name: "CruiseMaxVals1",
          current: String(currentParams.CruiseMaxVals1 ?? "200"),
          recommended: "145",
          reason: "10km/h 구간 가속도 상한을 1.45 m/s²로 완화하여 도심/정체 구간 급출발 충격을 방지합니다.",
        });
        recommendedParams.push({
          name: "DynamicTFollow",
          current: String(currentParams.DynamicTFollow ?? "30"),
          recommended: "12",
          reason: "선행차 가속 시 차간거리 급축소를 억제하여 안정적인 추종 간격을 유지합니다.",
        });
      }
    }
  }

  // Also enrich single-symptom responses with cross-domain findings if telemetry clearly flags them
  if (recommendedParams.length > 0 && (telemetryData?.longitudinalAnalysis || telemetryData?.lateralAnalysis)) {
    _appendFindingBasedParams(recommendedParams, telemetryData, currentParams, lang);
  }

  return {
    isFreeMode: true,
    summary,
    rootCause,
    driveQuality: evaluation.driveQuality,
    longitudinalReview: evaluation.longitudinalReview,
    lateralReview: evaluation.lateralReview,
    recommendedParams,
  };
}

function _mergeDomainReview(baseReview, aiReview, lang) {
  if (!aiReview || typeof aiReview !== "object") return baseReview;
  const status = ["good", "fair", "needs_tuning"].includes(aiReview.status) ? aiReview.status : baseReview.status;
  return {
    ...baseReview,
    status,
    statusLabel: _statusLabel(status, lang),
    headline: aiReview.headline ? String(aiReview.headline) : baseReview.headline,
    details: aiReview.details ? String(aiReview.details) : baseReview.details,
    strengths: Array.isArray(aiReview.strengths) && aiReview.strengths.length > 0
      ? aiReview.strengths.map((s) => String(s)).filter(Boolean)
      : baseReview.strengths,
    improvements: Array.isArray(aiReview.improvements) && aiReview.improvements.length > 0
      ? aiReview.improvements.map((s) => String(s)).filter(Boolean)
      : baseReview.improvements,
  };
}

function normalizeAiResult(parsed, telemetryData, options = {}) {
  const lang = getActiveLanguage(options);
  const currentParams = telemetryData?.currentParams || {};
  const evaluation = buildComprehensiveEvaluation(telemetryData || {}, { lang, ...options });

  const defaultSummary = {
    ko: "AI 주행로그 분석이 완료되었습니다.",
    en: "AI driving log analysis completed successfully.",
    zh: "AI 行车日志分析已成功完成。",
  };
  const defaultCause = {
    ko: "로그 분석을 바탕으로 파라미터 추천값을 도출하였습니다.",
    en: "Derived optimal parameter recommendations based on telemetry log analysis.",
    zh: "根据行车数据分析得出最优推荐参数值。",
  };
  const defaultReason = {
    ko: "AI 주행로그 분석 기반 최적화 추천값",
    en: "Recommended value based on AI telemetry diagnosis.",
    zh: "基于 AI 行车数据诊断的推荐值",
  };

  const summary = String(parsed.summary || defaultSummary[lang] || defaultSummary.ko);
  const rootCause = String(parsed.rootCause || parsed.summary || defaultCause[lang] || defaultCause.ko);
  const rawParams = Array.isArray(parsed.recommendedParams) ? parsed.recommendedParams : [];

  const recommendedParams = rawParams.map((p) => ({
    name: String(p.name || ""),
    current: String(p.current ?? currentParams[p.name] ?? "-"),
    recommended: String(p.recommended ?? ""),
    reason: String(p.reason || defaultReason[lang] || defaultReason.ko),
  })).filter((p) => p.name && p.recommended);

  if (recommendedParams.length === 0) {
    return parseFreeformTextToResult(summary + "\n" + rootCause, telemetryData, options);
  }

  return {
    summary,
    rootCause,
    driveQuality: evaluation.driveQuality,
    longitudinalReview: _mergeDomainReview(evaluation.longitudinalReview, parsed.longitudinalReview, lang),
    lateralReview: _mergeDomainReview(evaluation.lateralReview, parsed.lateralReview, lang),
    recommendedParams,
  };
}

function parseFreeformTextToResult(text, telemetryData, options = {}) {
  const lang = getActiveLanguage(options);
  const currentParams = telemetryData?.currentParams || {};
  const lines = (text || "").split("\n").map((l) => l.trim()).filter(Boolean);

  const defaultSummary = {
    ko: "AI 주행로그 진단 분석 리포트",
    en: "AI Driving Log Diagnosis Report",
    zh: "AI 行车日志诊断分析报告",
  };
  const defaultCause = {
    ko: "주행 데이터 분석을 바탕으로 최적화 파라미터를 추천합니다.",
    en: "Recommending optimized parameters based on telemetry analysis.",
    zh: "基于行车数据分析推荐优化参数。",
  };

  const summary = lines.slice(0, 2).join(" ") || defaultSummary[lang] || defaultSummary.ko;
  const rootCause = lines.slice(2).join("\n") || text || defaultCause[lang] || defaultCause.ko;

  const knownParams = [
    "CruiseMaxVals0", "CruiseMaxVals1", "CruiseMaxVals2", "CruiseMaxVals3",
    "CruiseMaxVals4", "CruiseMaxVals5", "CruiseMaxVals6", "DynamicTFollow",
    "DynamicTFollowLC", "EnableSpeedTF", "TFollowGap1", "TFollowGap2",
    "TFollowGap3", "TFollowGap4", "AChangeCostStarting", "RadarReactionFactor",
    "StoppingAccel", "StopDistanceCarrot", "LateralTorqueKpV", "LateralTorqueKiV",
    "LateralTorqueKf", "LateralTorqueFriction", "LateralTorqueAccelFactor",
    "SteerRatioRate", "SteerActuatorDelay"
  ];

  const recommendedParams = [];
  for (const param of knownParams) {
    const regex = new RegExp(`${param}[^\\d\\w-]*([\\d.-]+)`, "i");
    const m = text.match(regex);
    if (m) {
      recommendedParams.push({
        name: param,
        current: String(currentParams[param] ?? "-"),
        recommended: m[1],
        reason: lang === "en" ? "Recommended by AI analysis" : (lang === "zh" ? "AI 文本分析推荐值" : "AI 텍스트 분석 결과 추천값"),
      });
    }
  }

  if (recommendedParams.length === 0) {
    if (lang === "en") {
      recommendedParams.push({
        name: "CruiseMaxVals1",
        current: String(currentParams.CruiseMaxVals1 ?? "200"),
        recommended: "145",
        reason: "Lowers 10 km/h acceleration ceiling to prevent aggressive catch-up surges.",
      });
      recommendedParams.push({
        name: "DynamicTFollow",
        current: String(currentParams.DynamicTFollow ?? "30"),
        recommended: "12",
        reason: "Prevents target follow distance from collapsing too aggressively during lead car acceleration.",
      });
    } else if (lang === "zh") {
      recommendedParams.push({
        name: "CruiseMaxVals1",
        current: String(currentParams.CruiseMaxVals1 ?? "200"),
        recommended: "145",
        reason: "将 10km/h 低速加速上限限制在 1.45 m/s²，避免跟车起步时突兀窜车。",
      });
      recommendedParams.push({
        name: "DynamicTFollow",
        current: String(currentParams.DynamicTFollow ?? "30"),
        recommended: "12",
        reason: "抑制前车加速时目标跟车距离骤缩，保持平顺稳定的跟车过渡。",
      });
    } else {
      recommendedParams.push({
        name: "CruiseMaxVals1",
        current: String(currentParams.CruiseMaxVals1 ?? "200"),
        recommended: "145",
        reason: "도심 및 정체 구간 선행차 추종 시 급가속 충격 방지",
      });
      recommendedParams.push({
        name: "DynamicTFollow",
        current: String(currentParams.DynamicTFollow ?? "30"),
        recommended: "12",
        reason: "선행차 가속 시 차간거리 급축소 억제 및 부드러운 간격 유지",
      });
    }
  }

  const evaluation = buildComprehensiveEvaluation(telemetryData || {}, { lang, ...options });
  return {
    summary,
    rootCause,
    driveQuality: evaluation.driveQuality,
    longitudinalReview: evaluation.longitudinalReview,
    lateralReview: evaluation.lateralReview,
    recommendedParams,
  };
}

function extractJsonFromResponse(text, telemetryData = null, options = {}) {
  if (!text || typeof text !== "string") {
    throw new Error("AI로부터 응답 데이터가 전달되지 않았습니다.");
  }

  let str = text.trim();

  // 1. Remove markdown fences if wrapped in ```json ... ```
  const fenceMatch = str.match(/```(?:json)?\s*([\s\S]*?)\s*```/i);
  if (fenceMatch) {
    str = fenceMatch[1].trim();
  }

  // 2. Find outermost '{' and '}'
  const firstBrace = str.indexOf("{");
  const lastBrace = str.lastIndexOf("}");
  if (firstBrace !== -1 && lastBrace > firstBrace) {
    const jsonCandidate = str.slice(firstBrace, lastBrace + 1);
    try {
      const parsed = JSON.parse(jsonCandidate);
      if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
        return normalizeAiResult(parsed, telemetryData, options);
      }
    } catch {
      try {
        const sanitized = jsonCandidate.replace(/,\s*([\}\]])/g, "$1");
        const parsed = JSON.parse(sanitized);
        if (parsed && typeof parsed === "object") {
          return normalizeAiResult(parsed, telemetryData, options);
        }
      } catch {}
    }
  }

  // 3. Fallback: Parse freeform text safely without throwing raw SyntaxError
  return parseFreeformTextToResult(text, telemetryData, options);
}

export async function callAiTuner(telemetryData, userIssueText, config, signal = null, options = {}) {
  const providerKey = config.provider || "free";
  const lang = getActiveLanguage(options);
  const systemPrompt = buildSystemPrompt(lang);

  // Case 1: Default Free Mode (Built-in Rule Engine)
  if (providerKey === "free") {
    return analyzeWithBuiltinEngine(telemetryData, userIssueText, { ...options, lang });
  }

  // Case 2: Personal AI API Provider
  const provider = AI_PROVIDERS[providerKey];
  if (!provider) throw new Error(`지원하지 않는 AI Provider입니다: ${providerKey}`);

  const apiKey = (config.keys?.[providerKey] || config.apiKey || "").trim();
  if (!apiKey && providerKey !== "custom") {
    throw new Error(`AI API Key가 설정되지 않았습니다. [AI 모델 설정] 탭에서 API Key를 입력해주세요.`);
  }

  const model = config.model || (provider.models?.[0] || "");
  if (!model) {
    throw new Error(`사용할 AI 세부 모델이 선택되지 않았습니다. [AI 모델 설정]에서 모델을 선택해주세요.`);
  }

  const userContent = buildUserPrompt(telemetryData, userIssueText, { ...options, lang });
  let responseText = "";

  let emptyDiagnosticReason = "";

  if (providerKey === "gemini") {
    const url = provider.endpoint.replace("{model}", model).replace("{key}", apiKey);
    const isHighBudgetGemini = /gemini-(2\.5|3|4|exp)|thinking|pro|neon/i.test(model);
    const maxOutputTokens = isHighBudgetGemini ? 16384 : 8192;
    const responseSchema = {
      type: "OBJECT",
      properties: {
        summary: { type: "STRING" },
        rootCause: { type: "STRING" },
        longitudinalReview: {
          type: "OBJECT",
          properties: {
            status: { type: "STRING" },
            headline: { type: "STRING" },
            details: { type: "STRING" },
            strengths: { type: "ARRAY", items: { type: "STRING" } },
            improvements: { type: "ARRAY", items: { type: "STRING" } },
          }
        },
        lateralReview: {
          type: "OBJECT",
          properties: {
            status: { type: "STRING" },
            headline: { type: "STRING" },
            details: { type: "STRING" },
            strengths: { type: "ARRAY", items: { type: "STRING" } },
            improvements: { type: "ARRAY", items: { type: "STRING" } },
          }
        },
        recommendedParams: {
          type: "ARRAY",
          items: {
            type: "OBJECT",
            properties: {
              name: { type: "STRING" },
              current: { type: "STRING" },
              recommended: { type: "STRING" },
              reason: { type: "STRING" }
            },
            required: ["name", "recommended", "reason"]
          }
        }
      },
      required: ["summary", "rootCause", "recommendedParams"]
    };

    const extractGeminiText = (data) => {
      const candidate = data?.candidates?.[0] || {};
      const parts = Array.isArray(candidate?.content?.parts) ? candidate.content.parts : [];
      const nonThought = parts
        .filter((p) => !p.thought && typeof p.text === "string" && p.text.trim().length > 0)
        .map((p) => p.text)
        .join("");
      if (nonThought.trim()) return nonThought;

      // Some reasoning models omit explicit non-thought boundaries or embed JSON in text
      const anyText = parts
        .filter((p) => typeof p.text === "string" && p.text.trim().length > 0)
        .map((p) => p.text)
        .join("");
      if (anyText.includes("{") && anyText.includes("}")) {
        return anyText;
      }
      return "";
    };

    const callGeminiOnce = async (useSchema) => {
      const generationConfig = {
        temperature: 0.1,
        maxOutputTokens,
        responseMimeType: "application/json",
      };
      if (useSchema) {
        generationConfig.responseSchema = responseSchema;
      }
      const reqBody = {
        systemInstruction: {
          parts: [{ text: systemPrompt }]
        },
        contents: [
          { role: "user", parts: [{ text: userContent }] }
        ],
        generationConfig,
      };
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(reqBody),
        signal,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data?.error?.message || `Gemini API 호출 실패 (HTTP ${res.status})`);
      }
      const reason = data?.candidates?.[0]?.finishReason || data?.promptFeedback?.blockReason || "";
      return { text: extractGeminiText(data), reason };
    };

    let attempt = await callGeminiOnce(true);
    if (!attempt.text.trim()) {
      // Retry once without strict responseSchema (helps reasoning models that stall or exhaust tokens on nested schemas)
      attempt = await callGeminiOnce(false);
    }
    responseText = attempt.text;
    emptyDiagnosticReason = attempt.reason;

  } else if (providerKey === "openai" || providerKey === "grok" || providerKey === "custom") {
    const url = providerKey === "custom" && config.customEndpoint ? config.customEndpoint : provider.endpoint;
    const headers = { "Content-Type": "application/json" };
    if (apiKey) headers["Authorization"] = `Bearer ${apiKey}`;

    const res = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify({
        model,
        messages: [
          { role: "system", content: systemPrompt },
          { role: "user", content: userContent },
        ],
        temperature: 0.1,
      }),
      signal,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data?.error?.message || `${provider.name} API 호출 실패 (HTTP ${res.status})`);
    }
    responseText = data?.choices?.[0]?.message?.content || "";

  } else if (providerKey === "claude") {
    const res = await fetch(provider.endpoint, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-api-key": apiKey,
        "anthropic-version": "2023-06-01",
        "dangerously-allow-browser": "true",
      },
      body: JSON.stringify({
        model,
        max_tokens: 3000,
        system: systemPrompt,
        messages: [{ role: "user", content: userContent }],
        temperature: 0.1,
      }),
      signal,
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data?.error?.message || `Claude API 호출 실패 (HTTP ${res.status})`);
    }
    responseText = data?.content?.[0]?.text || "";
  }

  if (!responseText || !responseText.trim()) {
    const reasonSuffix = emptyDiagnosticReason ? ` (finishReason: ${emptyDiagnosticReason})` : "";
    throw new Error(`AI 응답이 비어있습니다${reasonSuffix}. 무료 분석 모드나 다른 모델을 시도해주세요.`);
  }
  return extractJsonFromResponse(responseText, telemetryData, { ...options, lang });
}
