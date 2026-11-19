/**
 * REQ-20260927-084：特征重要性那一格的**行为**守卫（真 JS 引擎跑页内那份源码）。
 *
 * 病灶不是"显示得不好看"，是**三态塌成一态**：旧脚本 `const features = models['xgboost'] || [];`
 * 之后紧跟 `if (!features.length) return;` —— 于是这四件完全不同的事在屏幕上长得一模一样：
 *   ① 本轮就没有 xgboost（胜出的可能是决策树）
 *   ② 日志文件读不动（后端 503）
 *   ③ 跑完了但这一轮没落特征重要性（后端 404 + no_feature_importance_in_run）
 *   ④ 一次都没跑过（后端 404 + no_run_yet）
 * 而读者看到的只是一张永远空白的卡片——空白在这里被读成"没这个功能"。
 *
 * Python 侧的 test_web_app 能证明接口返回了哪个 reason，证明不了**屏幕上那句话**，
 * 也证明不了"旧图有没有被清掉"。所以这里跑页面自己那份源码：
 * 装置在 tests/js/page_harness.mjs（与 dashboard_identity.test.mjs 共用一份，不分叉）。
 *
 * 跑法（门禁自动收 tests/js/*.test.mjs）：node --test tests/js/dashboard_featimp.test.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { makeLoader, flush } from './page_harness.mjs';

// ---------- 纯函数的取法：从页内脚本原样抠出来跑，不在测试里另抄一份 ----------
const TPL = path.resolve(import.meta.dirname, '..', '..', 'dashboard', 'index.html');
const PAGE = fs.readFileSync(TPL, 'utf8');
const BOX = PAGE.match(/\/\/ FEATIMP_VERDICT_START([\s\S]*?)\/\/ FEATIMP_VERDICT_END/);
assert.ok(BOX, '页内脚本里找不到 FEATIMP_VERDICT 哨兵框——函数搬家了，这条守卫要跟着改');
assert.equal(PAGE.match(/\/\/ FEATIMP_VERDICT_START/g).length, 1,
             '哨兵框出现多次，抠出来的就不是被测的那一份');
const PURE = new Function(BOX[1] + ';return featImpVerdict;')();

function verdict(status, body, thrown) {
  return PURE(status, body, thrown);
}

// ---- 后端 payload 替身：字段形状照 src/web_app.py 的 _featimp_envelope() ----
const OK = {
  models: {
    decision_tree: [
      { feature: 'ma5', importance: 0.31 },
      { feature: 'rsi14', importance: 0.12 },
    ],
    lightgbm: [
      { feature: 'ma5', importance: 0.4 },
      { feature: 'vol20', importance: 0.05 },
    ],
    // 现网 #2 就是这个形状：xgboost 有数据、但本轮胜出的是决策树。
    // 旧脚本 `models['xgboost'] || …` 挑的第一个恰好是它 —— 这条夹具就是为了让硬选回来时必红。
    xgboost: [{ feature: 'gbdt_only', importance: 0.99 }],
  },
  best_model: '决策树', best_key: 'decision_tree',
  version: 'v20260927_090000', run_time: '2026-09-27T09:00:00',
  models_without_importance: [],
};
const OTHER_ROUTES = {
  '/api/active': { body: { state: 'active', level: 'ok', id: 41, version: 'v20260927_090000',
    model_name: '决策树', auc: 0.51, accuracy: 0.5, feature_count: 2, train_date: '2026-09-27',
    total_rows: 41, version_rows: 1, active_rows: 1 } },
  '/api/predictions': { body: { time: '2026-09-27T09:00:00', run_age_days: 0,
    version: 'v20260927_090000', version_rows: 1, best_model: '决策树', best_auc: 0.51,
    models_in_run: 2, signal_dates: ['2026-09-26'], predictions: [] } },
  '/api/models': { body: [{ id: 41, version: 'v20260927_090000', model_name: '决策树',
    train_samples: 100, test_samples: 40, auc: 0.51, status: 'approved',
    created_at: '2026-09-27 09:00:00', version_rows: 1 }] },
  '/api/pending': { body: [] },
};
const defaults = () => Object.assign({}, OTHER_ROUTES, { '/api/feature-importance': { body: OK } });
const loadPage = makeLoader(defaults());

const E404 = (reason, error) => ({ status: 404, body: { error: error || reason, reason } });
const S503 = { status: 503, body: { error: '日志文件读不动', reason: 'source_unavailable' } };
const BAR = /width:\d+(\.\d+)?%;height:100%/;
const BAR_G = new RegExp(BAR.source, 'g');
const nBars = html => (html.match(BAR_G) || []).length;

// ---------- 第一组：纯函数真值表（十态两两不共句）----------

test('featImpVerdict 十态各有自己的一句话，两两不许重复', () => {
  const cases = [
    ['net_error', [0, {}, 'TypeError: Failed to fetch']],
    ['source_down', [503, { error: 'x', reason: 'source_unavailable' }, '']],
    ['no_run', [404, { error: 'x', reason: 'no_run_yet' }, '']],
    ['empty_log', [404, { error: 'x', reason: 'empty_log' }, '']],
    ['run_no_data', [404, { error: 'x', reason: 'no_feature_importance_in_run' }, '']],
    ['other_http', [500, { error: 'x' }, '']],
    ['no_models', [200, { models: {} }, '']],
    ['model_empty', [200, { models: { decision_tree: [] }, best_key: 'decision_tree',
      best_model: '决策树' }, '']],
    ['chart', [200, { models: OK.models, best_key: 'decision_tree' }, '']],
    ['chart_guessed', [200, { models: OK.models, best_key: null, best_model: 'KNN' }, '']],
  ];
  const seen = [];
  for (const [want, args] of cases) {
    const v = verdict(...args);
    assert.equal(v.kind, want, `${want} 那一格被念成了 ${v.kind}`);
    seen.push([want, v.text]);
  }
  // 出图那两格文本为空（话在渲染层拼），其余八格必须各有各的句子
  const said = seen.filter(([, t]) => t);
  assert.equal(said.length, 8, '该有话的格子数不对：' + said.map(([k]) => k).join(','));
  const byText = new Map();
  for (const [k, t] of said) {
    assert.ok(!byText.has(t), `${k} 和 ${byText.get(t)} 共用同一句话：${t}`);
    byText.set(t, k);
  }
});

test('「查不了」与「这一轮没有」分属 fault 两侧，判据不许糊在一起', () => {
  const fault = ['net_error', 'source_down', 'empty_log', 'other_http'];
  const missing = ['no_run', 'run_no_data', 'no_models', 'model_empty', 'chart', 'chart_guessed'];
  for (const v of [
    verdict(0, {}, 'boom'), verdict(503, { reason: 'source_unavailable' }, ''),
    verdict(404, { reason: 'empty_log' }, ''), verdict(500, {}, '')]) {
    assert.equal(v.fault, true, v.kind + ' 是"查不了"，fault 必须为真');
    assert.ok(fault.includes(v.kind), v.kind);
  }
  for (const v of [
    verdict(404, { reason: 'no_run_yet' }, ''), verdict(404, { reason: 'no_feature_importance_in_run' }, ''),
    verdict(200, { models: {} }, ''), verdict(200, { models: { a: [] }, best_key: 'a' }, '')]) {
    assert.equal(v.fault, false, v.kind + ' 是"确实没有"，不许当故障留着旧图');
    assert.ok(missing.includes(v.kind), v.kind);
  }
});

test('认不出胜出模型时宁可给 null 也不猜：猜来的图必须自己声明不是胜出的那个', () => {
  const v = verdict(200, { models: OK.models, best_key: null, best_model: '决策树' }, '');
  assert.equal(v.kind, 'chart_guessed');
  assert.equal(v.key, 'decision_tree', '第一个键只是"看得见的样本"');
  assert.equal(v.guessed, true);
  assert.equal(v.best, '决策树');
  // best_key 指到了 models 里不存在的键：同样不许退回头一个当胜出
  const w = verdict(200, { models: OK.models, best_key: 'knn', best_model: 'KNN' }, '');
  assert.equal(w.kind, 'chart_guessed', 'best_key 落空还当胜出渲染 = 硬选回来了');
  assert.equal(w.guessed, true);
  // 反过来：best_key 指向一个真有数据的键（含 xgboost 获胜的正常轮）就该照它出图
  const x = verdict(200, { models: OK.models, best_key: 'xgboost', best_model: 'XGBoost' }, '');
  assert.equal(x.kind, 'chart', 'xgboost 正常胜出却被当成"猜的"：识别函数不能一律不认');
  assert.equal(x.guessed, undefined);
});

// ---------- 第二组：真跑渲染，读它写进容器的那句话 ----------

test('出图那一格：条形 + 出处三件齐（哪个模型 · 哪一轮 · 什么时候跑的）', async () => {
  const page = await loadPage();
  const html = page.notes.featureImportance.html;
  assert.match(html, /ma5/);
  assert.ok(BAR.test(html), '一张条形都没有：' + html);
  assert.match(html, /模型: DECISION TREE/);
  assert.match(html, /本轮胜出/);
  assert.match(html, /v20260927_090000/);
  assert.match(html, /2026-09-27T09:00:00/);
  assert.doesNotMatch(html, /NaN/, '条形宽度出现 NaN：' + html);
  assert.doesNotMatch(html, /gbdt_only/,
                      '画出了 xgboost 的特征而本轮胜出是决策树 = 硬选 `models[\'xgboost\']` 回来了');
});

test('xgboost 正常胜出的那一轮照它出图（认模型不是"一律不认"）', async () => {
  const page = await loadPage({
    '/api/feature-importance': { body: { ...OK, best_key: 'xgboost', best_model: 'XGBoost' } } });
  const html = page.notes.featureImportance.html;
  assert.match(html, /gbdt_only/);
  assert.match(html, /模型: XGBOOST/);
  assert.doesNotMatch(html, /不是本轮胜出的模型/);
  assert.doesNotMatch(html, /ma5/);
});

test('「这一轮没有」必须把上一轮的图清掉：旧图不许替本轮答话', async () => {
  const page = await loadPage();
  assert.match(page.notes.featureImportance.html, /ma5/);
  page.setRoute('/api/feature-importance', E404('no_feature_importance_in_run', '这一轮跑完了，但没有落特征重要性数据'));
  await page.fns.loadFeatureImportance();
  await flush();
  const html = page.notes.featureImportance.html;
  assert.doesNotMatch(html, /ma5/, '旧图还留在场上 = 上一轮的重要性替这一轮答话');
  assert.doesNotMatch(html, BAR, '还画着条形：' + html);
  assert.match(html, /这一轮跑完了，但没有落特征重要性数据/);
  assert.doesNotMatch(html, /查不了|读不动/, '"这一轮没有"不许说成"查不了"');
});

test('「查不了」反过来不清空：503 那一轮旧图仍在，并写明是几点拿的', async () => {
  const page = await loadPage();
  assert.match(page.notes.featureImportance.html, /ma5/);
  page.setRoute('/api/feature-importance', S503);
  await page.fns.loadFeatureImportance();
  await flush();
  const html = page.notes.featureImportance.html;
  assert.match(html, /数据源读不动/);
  assert.match(html, /HTTP 503/);
  assert.match(html, /不是(&quot;|")还没跑(&quot;|")/);
  assert.match(html, /ma5/, '把旧图清空 = 把"查不了"演成"这一轮没有"');
  assert.match(html, /下面还是 \d\d:\d\d:\d\d 拿到的旧值/);
});

test('第一轮就查不了：说"从未成功拿到过值"，不许编一个旧时刻', async () => {
  const page = await makeLoader(OTHER_ROUTES)({ '/api/feature-importance': S503 });
  const html = page.notes.featureImportance.html;
  assert.match(html, /从未成功拿到过值/);
  assert.doesNotMatch(html, /下面还是 \d\d:\d\d:\d\d/);
  assert.match(html, /数据源读不动/);
});

test('网络断了 ≠ 后端说没有：fetch 抛异常那一格要自带归因', async () => {
  const page = await makeLoader(OTHER_ROUTES)({
    '/api/feature-importance': new Error('TypeError: Failed to fetch') });
  const html = page.notes.featureImportance.html;
  assert.match(html, /请求没成功/);
  assert.match(html, /TypeError: Failed to fetch/);
  assert.match(html, /不代表这一轮没有/);
  assert.doesNotMatch(html, /还没有任何流水线运行记录/);
  assert.doesNotMatch(html, /一个模型的特征重要性都没带回来/,
                      '网络断了被念成"接口通了但没数据" = 归因指错了地方');
});

test('「没跑过」与「跑完但没落数据」是两句话（旧脚本里两者都渲染成空白）', async () => {
  const a = await makeLoader(Object.assign({}, OTHER_ROUTES, {
    '/api/feature-importance': E404('no_run_yet', '还没有跑过流水线') }))();
  const b = await makeLoader(Object.assign({}, OTHER_ROUTES, {
    '/api/feature-importance': E404('empty_log', '日志为空') }))();
  assert.match(a.notes.featureImportance.html, /还没有任何流水线运行记录/);
  assert.match(b.notes.featureImportance.html, /流水线日志是空列表/);
  assert.doesNotMatch(a.notes.featureImportance.html, /空列表/);
  assert.doesNotMatch(b.notes.featureImportance.html, /还没有任何/);
  for (const html of [a.notes.featureImportance.html, b.notes.featureImportance.html]) {
    assert.doesNotMatch(html, /class="empty-state"\s*>\s*<div>\s*<\/div>/, '空句子 = 一张空白卡片');
  }
});

test('本轮训了但没落数据的模型要点名，不许悄悄只画有数的那个', async () => {
  const page = await loadPage({
    '/api/feature-importance': { body: { ...OK,
      models: { decision_tree: OK.models.decision_tree },
      models_without_importance: ['lstm', 'stock_transformer'] } } });
  const html = page.notes.featureImportance.html;
  assert.match(html, /本轮训了但没落特征重要性的模型/);
  assert.match(html, /lstm、stock_transformer/);
  assert.match(html, /LSTM\/Transformer 没有属正常/, '不写这句会被读成流水线漏了东西');
});

test('超过 10 个特征要交代分母：卡片标题是 Top 10，剩下的看不见', async () => {
  const many = Array.from({ length: 14 }, (_, i) => ({ feature: 'f' + i, importance: 1 - i / 100 }));
  const page = await loadPage({
    '/api/feature-importance': { body: { ...OK, models: { decision_tree: many } } } });
  const html = page.notes.featureImportance.html;
  assert.match(html, /一共 14 个特征/);
  assert.match(html, /其余 4 个看不见/);
  assert.equal(nBars(html), 10, '画出来的条形数不等于 Top 10');
});

test('全 0 重要性画成 0% 宽度，不许画成 width:NaN%', async () => {
  const zeros = [{ feature: 'a', importance: 0 }, { feature: 'b', importance: 0 }];
  const page = await loadPage({
    '/api/feature-importance': { body: { ...OK, models: { decision_tree: zeros } } } });
  const html = page.notes.featureImportance.html;
  assert.doesNotMatch(html, /NaN/);
  assert.match(html, /width:0\.0%/);
  assert.match(html, /a/);
});

test('猜来的那一张必须自己声明"不是本轮胜出的模型"，并带告警色', async () => {
  const page = await loadPage({
    '/api/feature-importance': { body: { ...OK, best_key: null } } });
  const html = page.notes.featureImportance.html;
  assert.match(html, /下面这个不是本轮胜出的模型/);
  assert.match(html, /胜出：决策树/);
  assert.match(html, /class="note-line warn"/);
  assert.match(html, /ma5/, '仍然画图，只是把身份说清楚');
});

test('特征重要性不跟着 /api/models 一起哑：训练历史坏了它照样刷新一轮', async () => {
  const page = await loadPage();
  assert.match(page.notes.featureImportance.html, /ma5/);
  // 下一拍：/api/models 坏了，特征重要性接口给出了**新**的一轮（lightgbm 胜出）
  page.setRoute('/api/models', S503);
  page.setRoute('/api/feature-importance', { body: { ...OK, best_key: 'lightgbm',
    best_model: 'LightGBM', version: 'v20260928_090000', run_time: '2026-09-28T09:00:00' } });
  await page.tick();
  const html = page.notes.featureImportance.html;
  assert.match(html, /vol20/, '还停在上一轮的图 = 出处被别的接口卡住');
  assert.match(html, /v20260928_090000/);
  assert.match(html, /模型: LIGHTGBM/);
});

test('库里的特征名不许撕开页面', async () => {
  const evil = '<img src=x onerror=alert(1)>';
  const page = await loadPage({
    '/api/feature-importance': { body: { ...OK, models: { decision_tree: [
      { feature: evil, importance: 0.5 }] } } } });
  const html = page.notes.featureImportance.html;
  assert.doesNotMatch(html, /<img src=x/);
  assert.match(html, /&lt;img/);
});
