/**
 * REQ-20261102-003：看板“当日风险计数”那一行的行为守卫。
 *
 * 钉住四句话不塌成一句：
 *   有计数 / 零计数 / 计算失败 / 旧日志没有字段（以及接口读不到时不许留旧值）。
 *
 * 跑法：node --test tests/js/dashboard_risk.test.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { makeLoader } from './page_harness.mjs';

const PRED = {
  time: '2026-11-02T08:45:00', run_age_days: 0, version: 'v20261102_084500',
  best_model: '随机森林', best_auc: 0.5074, models_in_run: 6,
  signal_dates: ['2026-10-30'],
  predictions: [
    { stock_code: 'SH603256', trade_date: '2026-10-30', close_price: 76.0,
      probability: 0.7088, prediction: 1, signal: '看涨' },
  ],
  risk_summary: {
    status: 'ok', as_of: '2026-10-30', n_stocks: 112, n_wvf_green: 35,
    n_wvf_onset: 4, n_macd_hist_dn: 4, n_onset_and_hist_dn: 0, n_no_wvf: 0,
  },
};

const DEFAULTS = {
  '/api/active': { body: { state: 'none_approved', error: '没有线上模型', reason: 'none_approved' } },
  '/api/predictions': { body: PRED },
  '/api/models': { body: [] },
  '/api/pending': { body: [] },
  '/api/feature-importance': { body: { models: {}, models_without_importance: [] } },
};

const loadPage = makeLoader(DEFAULTS);

test('有旗标：显示截面日期、两类计数与“不是买卖建议”，用琥珀色', async () => {
  const page = await loadPage();
  const note = page.notes.riskNote;
  assert.match(note.text, /2026-10-30/);
  assert.match(note.text, /WVF 绿柱首日 4 只/);
  assert.match(note.text, /MACD 柱翻绿 4 只/);
  assert.match(note.text, /不是买卖建议/);
  assert.match(note.cls, /warn/);
  assert.doesNotMatch(page.notes.predictions.html, /risk-badge/,
    '前 10 条没有 risk 时不应凭空长出徽标');
});

test('零旗标：明说 0 只，但不用告警色', async () => {
  const page = await loadPage({
    '/api/predictions': { body: {
      ...PRED,
      risk_summary: { ...PRED.risk_summary, n_wvf_onset: 0, n_macd_hist_dn: 0 },
    } },
  });
  assert.match(page.notes.riskNote.text, /WVF 绿柱首日 0 只/);
  assert.match(page.notes.riskNote.text, /MACD 柱翻绿 0 只/);
  assert.doesNotMatch(page.notes.riskNote.cls, /warn/);
});

test('计算失败：点名错误，不显示 0', async () => {
  const page = await loadPage({
    '/api/predictions': { body: {
      ...PRED,
      risk_summary: { status: 'error', error: '缺少列: low_price' },
    } },
  });
  assert.match(page.notes.riskNote.text, /风险旗标计算失败/);
  assert.match(page.notes.riskNote.text, /缺少列: low_price/);
  assert.doesNotMatch(page.notes.riskNote.text, /0 只/);
  assert.match(page.notes.riskNote.cls, /warn/);
});

test('旧日志没有风险字段：灰色说明，不冒充 0 风险', async () => {
  const old = { ...PRED };
  delete old.risk_summary;
  const page = await loadPage({ '/api/predictions': { body: old } });
  assert.match(page.notes.riskNote.text, /没有风险旗标数据/);
  assert.doesNotMatch(page.notes.riskNote.text, /0 只/);
  assert.match(page.notes.riskNote.cls, /dead/);
});

test('接口读不到：旧计数必须被替换成“不可用”', async () => {
  const page = await loadPage();
  assert.match(page.notes.riskNote.text, /4 只/);
  page.setRoute('/api/predictions', new Error('boom'));
  await page.fns.loadPredictions();
  assert.match(page.notes.riskNote.text, /这一格不可用/);
  assert.doesNotMatch(page.notes.riskNote.text, /4 只/);
  assert.match(page.notes.riskNote.cls, /dead/);
});
