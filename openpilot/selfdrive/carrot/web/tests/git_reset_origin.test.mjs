import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const runtimeSource = await readFile(
  new URL("../src/features/tools/runtime.js", import.meta.url),
  "utf8",
);
const generatedToolsSource = await readFile(
  new URL("../js/generated/tools.js", import.meta.url),
  "utf8",
);

test("git reset popup exposes reset to origin and dispatches @{u} reset with status refresh", () => {
  const start = runtimeSource.indexOf("async function runGitResetMode(mode)");
  const end = runtimeSource.indexOf('bindOnce("btnGitBranch"', start);
  const block = runtimeSource.slice(start, end);

  assert.match(block, /label:\s*"reset to origin",\s*value:\s*"origin",\s*danger:\s*true/);
  assert.match(block, /const target = isOrigin \? "@\{u\}" : "HEAD"/);
  assert.match(block, /await runTool\("git_reset", \{ mode: gitMode, target \}\)/);
  assert.match(block, /await refreshToolsMetaInfo\(\)/);
  assert.match(block, /await refreshGitPullStatus\(\{ force: true \}\)/);
  assert.match(block, /if \(result\?\.updated && await appConfirm\(/);
});

test("translation packs define git_reset_origin_confirm and git_reset_head_prompt", async () => {
  for (const locale of ["ko", "en", "zh"]) {
    const src = await readFile(new URL(`../js/translations/${locale}.js`, import.meta.url), "utf8");
    assert.match(src, /git_reset_origin_confirm:/, `${locale}.js missing git_reset_origin_confirm`);
    assert.match(src, /git_reset_head_prompt:/, `${locale}.js missing git_reset_head_prompt`);
  }
});

test("generated tools bundle contains reset to origin and @{u}", () => {
  assert.ok(generatedToolsSource.includes("reset to origin"));
  assert.ok(generatedToolsSource.includes("@{u}"));
});
