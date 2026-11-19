/**
 * DEC-20261104-001：看板“当日风险名单”小表的行为守卫。
 * 跑法：node --test tests/js/dashboard_risklist.test.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { makeLoader } from './page_harness.mjs';

const RISK_ROWS = [
  { stock_code: 'SH600000', flags: ['WVF_GREEN_ONSET', 'MACD_HIST_DN'],
    wvf: 8.4, wvf_onset: true, macd_hist: -0.02, macd_hist_dn: true },
  { stock_code: 'SZ000001', flags: ['WVF_GREEN_ONSET'],
    wvf: 6.25, wvf_onset: true, macd_hist: 0.1, macd_hist_dn: false },
  { stock_code: 'SZ300142', flags: ['MACD_HIST_DN'],
    wvf: 1.1, wvf_onset: false, macd_hist: -0.05, macd_hist_dn: true },
  { stock_code: 'SH603256', flags: ['WVF_GREEN_ONSET'],
    wvf: 7.75, wvf_onset: true, macd_hist: 0.2, macd_hist_dn: false },
  { stock_code: 'SZ002008', flags: ['MACD_HIST_DN'],
    wvf: 0.9, wvf_onset: false, macd_hist: -0.031, macd_hist_dn: true },
];

const PRED = {
  time: '2026-11-04T17:45:00', run_age_days: 0, version: 'v20261104_174500',
  best_model: '随机森林', best_auc: 0.5074, models_in_run: 6,
  signal_dates: ['2026-11-03'],
  predictions: [
    { stock_code: 'SH603256', trade_date: '2026-11-03', close_price: 76.0,
      probability: 0.7088, prediction: 1, signal: '看涨' },
  ],
  risk_summary: {
    status: 'ok', as_of: '2026-11-03', n_stocks: 112, n_wvf_green: 35,
    n_wvf_onset: 4, n_macd_hist_dn: 4, n_onset_and_hist_dn: 0, n_no_wvf: 0,
  },
  risk_list: RISK_ROWS,
};

const DEFAULTS = {
  '/api/active': { body: { state: 'none_approved', error: '没有线上模型', reason: 'none_approved' } },
  '/api/predictions': { body: PRED },
  '/api/models': { body: [] },
  '/api/pending': { body: [] },
  '/api/feature-importance': { body: { models: {}, models_without_importance: [] } },
};

const loadPage = makeLoader(DEFAULTS);

test('有名单：渲染 5 行、旗标各自成徽标', async () => {
  const page = await loadPage();
  const note = page.notes.riskListNote;
  assert.match(note.text, /当日风险名单 5 只/);
  assert.match(note.text, /2026-11-03/);
  assert.match(note.text, /不是买卖建议/);
  assert.match(note.cls, /warn/);
  const html = page.notes.riskList.html;
  assert.equal((html.match(/<tr>/g) || []).length, 6);
  for (const code of ['SH600000', 'SZ000001', 'SZ300142', 'SH603256', 'SZ002008']) {
    assert.match(html, new RegExp(code));
  }
  assert.equal((html.match(/class="risk-badge"/g) || []).length, 6);
});

test('空名单：明说 0 只，但不用告警色', async () => {
  const page = await loadPage({ '/api/predictions': { body: { ...PRED, risk_list: [] } } });
  assert.match(page.notes.riskListNote.text, /均为 0 只/);
  assert.doesNotMatch(page.notes.riskListNote.cls, /warn/);
  assert.match(page.notes.riskList.html, /今日无风险触发/);
});

test('旧日志没有 risk_list：灰色说明，不冒充 0', async () => {
  const old = { ...PRED };
  delete old.risk_list;
  delete old.risk_summary;
  const page = await loadPage({ '/api/predictions': { body: old } });
  const note = page.notes.riskListNote;
  assert.match(note.text, /没有风险名单/);
  assert.doesNotMatch(note.text, /0 只/);
  assert.match(note.cls, /dead/);
  assert.equal(page.notes.riskList.html, '');
});

test('本轮计算失败：名单区点名失败，不显示 0', async () => {
  const page = await loadPage({ '/api/predictions': { body: {
    ...PRED,
    risk_summary: { status: 'error', error: '缺少列: low_price' },
    risk_list: null,
  } } });
  assert.match(page.notes.riskListNote.text, /本轮风险计算失败/);
  assert.doesNotMatch(page.notes.riskListNote.text, /0 只/);
  assert.match(page.notes.riskListNote.cls, /dead/);
});

test('接口读不到：旧名单必须被清空并标“不可用”', async () => {
  const page = await loadPage();
  assert.match(page.notes.riskListNote.text, /5 只/);
  page.setRoute('/api/predictions', new Error('boom'));
  await page.fns.loadPredictions();
  assert.match(page.notes.riskListNote.text, /这一格不可用/);
  assert.doesNotMatch(page.notes.riskListNote.text, /5 只/);
  assert.match(page.notes.riskListNote.cls, /dead/);
  assert.equal(page.notes.riskList.html, '');
});
