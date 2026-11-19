/**
 * REQ-20260925-069：看板身份层的**行为**守卫（真 JS 引擎跑页内那份源码）。
 *
 * Python 侧能证明 /api/active 返回了 state / level / counts 这些键，证明不了**屏幕上那句话**。
 * 本 REQ 最坏的那一格正在展示层：旧脚本 `if (activeRes.ok){…}` + `catch(e){}` 空吞，
 * 于是「DB 连不上」「一条都没批准过」「激活记录的 pkl 丢了」三件事在界面上长得一模一样，
 * 而读者会把第一格读成第三格。只有真跑一次渲染函数、再读它写进 DOM 的字符串才分得出。
 *
 * 这里不起服务、不开端口：把 dashboard/index.html 里第一段 <script> 原样抽出来，
 * 配最小 DOM/fetch 替身在 node 里跑——被测的是页面自己那份源码，不是我另抄一份。
 * setInterval 被换成"记下回调"，所以"第一轮成功、第二轮接口坏了"能在同一个页面实例里演。
 *
 * 跑法（门禁自动收 tests/js/*.test.mjs）：node --test tests/js/dashboard_identity.test.mjs
 */

import test from 'node:test';
import assert from 'node:assert/strict';
import { makeLoader, flush } from './page_harness.mjs';

// ---- 后端 payload 替身：六态各一份，字段形状照 src/web_app.py 的返回 ----
const ACTIVE_OK = {
  state: 'active', level: 'ok', id: 31, version: 'v20260925_101010',
  model_name: '随机森林', auc: 0.6123, accuracy: 0.58, feature_count: 12,
  train_date: '2026-09-25', total_rows: 31, version_rows: 1, active_rows: 1,
};
const ACTIVE_OK_CLASH = {
  ...ACTIVE_OK, version: 'v20260905_114026', version_rows: 6, model_name: 'StockTransformer',
  level: 'warn',
  warning: '版本号 v20260905_114026 对应 6 行记录，它们共用同一个模型文件，`model_name` 只有一个是真的',
};
const ACTIVE_NONE_APPROVED = {
  error: '没有线上模型：库里 31 行记录**全是待审批**，一条都没批准过（审批闸门在生效，不是坏了）',
  state: 'none_approved', level: 'warn', reason: 'none_approved',
  counts: { total_rows: 31, approved: 0 },
};
const ACTIVE_FILE_MISSING = {
  error: '激活记录在（#31 版本 v20260905_114026），但它指向的模型文件不在：models/x.pkl',
  state: 'active_file_missing', level: 'fault', reason: 'active_file_missing',
  counts: { total_rows: 31, approved: 1 },
};
const ACTIVE_DB_DOWN = {
  error: '数据库连接失败', reason: 'db_unavailable', counts: null,
};
const PRED_OK = {
  time: '2026-09-25T10:10:10', run_age_days: 0, version: 'v20260925_101010',
  version_rows: 1, best_model: '随机森林', best_auc: 0.6123, models_in_run: 1,
  signal_dates: ['2026-09-25'], predictions: [
    { stock_code: 'SH600001', trade_date: '2026-09-25', close_price: 10.5,
      probability: 0.62, prediction: 1, signal: '看涨' },
  ],
};
const PRED_MIXED = {
  ...PRED_OK, version: 'v20260905_114026', version_rows: 6, models_in_run: 6,
  run_age_days: 20, signal_dates: ['2026-08-28', '2026-08-21'],
  identity_warning: '版本号 v20260905_114026 对应 6 行记录，榜上记名的那一个不一定是实际推理的那一个',
};
const MODELS_TWO = [
  { id: 31, version: 'v20260925_101010', model_name: '随机森林', train_samples: 100,
    test_samples: 40, auc: 0.61, status: 'pending', created_at: '2026-09-25 10:10:10',
    version_rows: 1 },
  { id: 6, version: 'v20260905_114026', model_name: '决策树', train_samples: 100,
    test_samples: 40, auc: 0.55, status: 'pending', created_at: '2026-09-05 11:40:26',
    version_rows: 6 },
];
const PENDING_TWO = [
  { id: 31, version: 'v20260925_101010', model_name: '随机森林', auc: 0.61, notes: 'x',
    version_rows: 1, approvable: true },
  { id: 5, version: 'v20260905_114026', model_name: '决策树', auc: 0.55, notes: '备选',
    version_rows: 6, approvable: false },
];
const ALL_OK = {
  '/api/active': { body: ACTIVE_OK },
  '/api/predictions': { body: PRED_OK },
  '/api/models': { body: MODELS_TWO },
  '/api/pending': { body: PENDING_TWO },
  // 形状照 src/web_app.py 的 _featimp_envelope()：出图那一格的断言在 dashboard_featimp.test.mjs
  '/api/feature-importance': { body: {
    models: { random_forest: [{ feature: 'ma5', importance: 0.31 },
                              { feature: 'rsi14', importance: 0.12 }] },
    best_model: '随机森林', best_key: 'random_forest',
    version: 'v20260925_101010', run_time: '2026-09-25T10:10:10',
    models_without_importance: [],
  } },
};

const loadPage = makeLoader(ALL_OK);

const ACTIVE404 = { status: 404, body: ACTIVE_NONE_APPROVED };

test('页内脚本能被真 JS 引擎解析，且关键函数一个不少', async () => {
  const page = await loadPage();   // 语法坏了 loadPage 直接抛
  for (const fn of ['loadActive', 'loadPredictions', 'loadModels', 'loadPending',
                    'loadBacktest', 'review', 'renderHistory', 'renderPredictions', 'note',
                    'readErr', 'kept', 'esc', 'hhmm']) {
    assert.equal(typeof page.fns[fn], 'function', `页内脚本里的 ${fn} 不见了或不是函数`);
  }
});

test('线上模型有货：出处上屏（记录 id + 训练日 + 台账行数），不带告警色', async () => {
  const { notes } = await loadPage();
  assert.match(notes.identityNote.text, /记录 #31/);
  assert.match(notes.identityNote.text, /训练于 2026-09-25/);
  assert.match(notes.identityNote.text, /台账共 31 行/);
  assert.doesNotMatch(notes.identityNote.cls, /warn/, '正常态不许着告警色：' + notes.identityNote.text);
});

test('六态之「全是待审批」= 设计态：说"没批准过"、灰色，不是故障色', async () => {
  const { notes } = await loadPage({ '/api/active': ACTIVE404 });
  assert.match(notes.identityNote.text, /全是待审批/);
  assert.match(notes.identityNote.text, /不是坏了/);
  assert.match(notes.identityNote.cls, /dead/);
  assert.doesNotMatch(notes.identityNote.cls, /warn/);
});

test('六态之「文件不在」= 故障态：说清记录在、文件没了，琥珀色', async () => {
  const { notes } = await loadPage({
    '/api/active': { status: 404, body: ACTIVE_FILE_MISSING } });
  assert.match(notes.identityNote.text, /模型文件不在/);
  assert.match(notes.identityNote.cls, /warn/);
});

test('「查不了」≠「没有」：db_unavailable 说的话和设计态不一样', async () => {
  const { notes } = await loadPage({
    '/api/active': { status: 503, body: ACTIVE_DB_DOWN } });
  assert.match(notes.identityNote.text, /查不了（数据库不可用）/);
  assert.doesNotMatch(notes.identityNote.text, /全是待审批/);
});

test('撞号线上模型：identityNote 点名"6 行共用"并带 warn 色', async () => {
  const { notes } = await loadPage({ '/api/active': { body: ACTIVE_OK_CLASH } });
  assert.match(notes.identityNote.text, /6 行/);
  assert.match(notes.identityNote.text, /共用同一个模型文件/);
  assert.match(notes.identityNote.cls, /warn/);
});

test('预测榜出处：交易日 + 版本号上屏', async () => {
  const { notes } = await loadPage();
  assert.match(notes.signalNote.text, /2026-09-25/);
  assert.match(notes.signalNote.text, /版本 v20260925_101010/);
});

test('混号 + 多交易日：signalNote 先说身份风险，带 warn 色', async () => {
  const { notes } = await loadPage({ '/api/predictions': { body: PRED_MIXED } });
  assert.match(notes.signalNote.text, /榜上记名的那一个不一定是实际推理的那一个/);
  assert.match(notes.signalNote.text, /2 个不同交易日/);
  assert.match(notes.signalNote.text, /这批信号已 20 天没更新/);
  assert.match(notes.signalNote.cls, /warn/);
});

test('训练历史：共用版本号的行在版本列点名，每行带自己的记录 id', async () => {
  const { notes } = await loadPage();
  assert.match(notes.historyNote.text, /2 条训练记录/);
  assert.match(notes.historyNote.text, /后端 LIMIT 20/,
              '只说"近 2 条"不说分母：读者会把 20 的窗口当成全部历史');
  assert.match(notes.historyNote.text, /1 条与其他记录共用版本号/);
  assert.match(notes.historyBody.html, /6 行共用此号/);
  assert.match(notes.historyBody.html, /#31/);
});

test('待审批：按钮走 id，撞号行说明"按号批准会一次上线 6 个"', async () => {
  const { notes } = await loadPage();
  assert.match(notes.pendingNote.text, /按记录 id 逐条操作/);
  assert.match(notes.pendingNote.text, /1 条的版本号被多行共用/);
  assert.match(notes.pendingList.html, /按号批准会一次上线 6 个/);
  assert.match(notes.pendingList.html, /data-id="5"/);
  assert.doesNotMatch(notes.pendingList.html, /data-v=/, '还留 data-v 就能按号盲批');
});

test('审批请求真的带 id、不带 version', async () => {
  const page = await loadPage({
    '/api/approve': { body: { ok: true, id: 5 } },
    '/api/reject': { body: { ok: true, id: 5 } },
  });
  // 第二行是撞号那行（#5 决策树，version_rows=6）
  await page.fns.review('approve', '5', '#5 决策树');
  const post = page.posts.find(p => p.url === '/api/approve');
  assert.ok(post, '没发出审批请求');
  assert.equal(post.body.id, 5);
  assert.equal(post.body.version, undefined);
});

test('后端 400（target_not_unique）原样弹出并教怎么改', async () => {
  const page = await loadPage({
    '/api/approve': { status: 400,
                      body: { error: '版本号 v20260905_114026 对应 6 行：#1=决策树…',
                              reason: 'target_not_unique' } },
  });
  await page.fns.review('approve', '5', '#5 决策树');
  await flush();
  assert.equal(page.alerts.length, 1, page.alerts.join('|'));
  assert.match(page.alerts[0], /对应 6 行/);
  assert.match(page.alerts[0], /请改用记录 id/);
});

test('刷新失败不清卡片：第二轮 503 时旧值仍在屏上，并写明是几点拿的', async () => {
  const page = await loadPage();
  assert.equal(page.notes.bestModel.text, '随机森林');
  page.setRoute('/api/active', { status: 503, body: ACTIVE_DB_DOWN });
  await page.tick();
  assert.equal(page.notes.bestModel.text, '随机森林', '读不到却把卡片清空 = 把"查不了"演成"没有"');
  assert.match(page.notes.identityNote.text, /查不了（数据库不可用）/);
  assert.match(page.notes.identityNote.text, /下面还是 \d\d:\d\d:\d\d 拿到的旧值/);
});

test('待审批接口坏了不说"无待审批版本"，且不清空已渲染的清单', async () => {
  const page = await loadPage();
  assert.match(page.notes.pendingList.html, /data-id="31"/);
  page.setRoute('/api/pending', { status: 503, body: ACTIVE_DB_DOWN });
  await page.tick();
  assert.match(page.notes.pendingNote.text, /待审批清单查不了（数据库不可用）/);
  assert.doesNotMatch(page.notes.pendingNote.text, /没有待审批/);
  assert.match(page.notes.pendingList.html, /data-id="31"/, '清单被清空 = 把故障演成空库');
});

test('渲染过的字段一律过 esc：库里的值不会撕开页面', async () => {
  const evil = '<img src=x onerror=alert(1)>';
  const page = await loadPage({
    '/api/models': { body: [{ ...MODELS_TWO[0], model_name: evil, id: 99 }] },
    '/api/pending': { body: [{ ...PENDING_TWO[0], model_name: evil, id: 99 }] },
  });
  assert.doesNotMatch(page.notes.pendingList.html, /<img src=x/, '待审批直出未转义');
  assert.match(page.notes.pendingList.html, /&lt;img/);
  assert.doesNotMatch(page.notes.historyBody.html, /<img src=x/);
});

// ---- 第二组：回测 / 交叉熵两张卡（loadBacktest）----
// 字段形状照 src/daily_pipeline.py：compute_cross_entropy 出数时**没有** status 键，
// 数据不足或算失败时只回 {"status": 原因}；逐日明细落盘时写的是 daily_results[-10:]。
const BT = {
  initial_capital: 1000000, final_capital: 1050000, total_return_pct: 5.0,
  annual_return_pct: 20.1, max_drawdown_pct: -8.2, sharpe_ratio: 1.12,
  win_rate_pct: 55.0, profit_loss_ratio: 1.31,
};
const CE_OK = {
  cross_entropy: 0.7094, daily_avg: 0.695, daily_std: 0.012,
  daily_results: Array.from({ length: 10 }, (_, i) => ({ date: `2026-09-0${i % 9 + 1}`, cross_entropy: 0.7 })),
};
const PRED_BT = { ...PRED_OK, backtest: BT, cross_entropy: CE_OK };

test('回测/交叉熵接口坏了：两格都要说话，绝不停在"暂无…运行流水线后显示"', async () => {
  const { notes } = await loadPage({
    '/api/predictions': { status: 503, body: ACTIVE_DB_DOWN } });
  assert.match(notes.backtestSection.html, /查不了（数据库不可用）/);
  assert.match(notes.backtestSection.html, /不是"还没跑"/);
  assert.match(notes.backtestSection.html, /HTTP 503/);
  assert.match(notes.crossEntropySection.html, /没查到/);
  assert.doesNotMatch(notes.backtestSection.html, /暂无/, '查不了被念成"暂无" = 三态又塌成两态');
});

test('交叉熵三态之「跑了但失败」：点名原因，不说"运行流水线后显示"', async () => {
  const { notes } = await loadPage({
    '/api/predictions': { body: { ...PRED_BT, cross_entropy: { status: '数据不足' } } } });
  assert.match(notes.crossEntropySection.html, /跑过了但没出数/);
  assert.match(notes.crossEntropySection.html, /数据不足/);
  assert.match(notes.crossEntropySection.html, /不是"还没跑"/);
  assert.doesNotMatch(notes.crossEntropySection.html, /运行流水线后显示/);
});

test('交叉熵三态之「这一轮没有」：和"跑了但失败"是两句话', async () => {
  const { notes } = await loadPage({
    '/api/predictions': { body: { ...PRED_BT, cross_entropy: {} } } });
  assert.match(notes.crossEntropySection.html, /那一轮没有交叉熵记录/);
  assert.match(notes.crossEntropySection.html, /没执行到/);
  assert.doesNotMatch(notes.crossEntropySection.html, /跑过了但没出数/);
  assert.doesNotMatch(notes.crossEntropySection.html, /数据不足/);
});

test('交叉熵出数：不伪造"评估状态：正常"，且把逐日明细的截断点名', async () => {
  const { notes } = await loadPage({ '/api/predictions': { body: PRED_BT } });
  assert.doesNotMatch(notes.crossEntropySection.html, /评估状态/,
                      '生产端没有任何状态字段，界面上那句"正常"是无依据判决');
  assert.match(notes.crossEntropySection.html, /最近 10 条/);
  assert.match(notes.crossEntropySection.html, /看不见/);
  assert.match(notes.crossEntropySection.html, /版本 v20260925_101010/);
});

test('回测那一格空着时，要说清是**哪一轮**没有回测', async () => {
  const { notes } = await loadPage({
    '/api/predictions': { body: { ...PRED_BT, backtest: {} } } });
  assert.match(notes.backtestSection.html, /版本 v20260925_101010 那一轮没有回测结果/);
  assert.doesNotMatch(notes.backtestSection.html, /运行流水线后显示/);
});

test('审批状态不借用行情色：已批准≠涨、已驳回≠跌', async () => {
  const page = await loadPage();
  page.fns.renderHistory([
    { ...MODELS_TWO[0], id: 41, status: 'approved' },
    { ...MODELS_TWO[0], id: 42, status: 'rejected' },
    { ...MODELS_TWO[0], id: 43, status: 'pending' },
  ]);
  const html = page.notes.historyBody.html;
  assert.match(html, /<td style="color:var\(--blue\)">已批准</, '已批准又用涨跌色：' + html);
  assert.match(html, /<td style="color:var\(--text2\)">已驳回</);
  assert.match(html, /<td style="color:var\(--orange\)">待审批</);
  assert.doesNotMatch(html, /color:var\(--(?:green|red)\)">已(批准|驳回)/);
});

test('每分钟刷新这一拍也要刷回测/交叉熵：出处不许停在旧轮次上', async () => {
  const page = await loadPage({ '/api/predictions': { body: PRED_BT } });
  assert.match(page.notes.crossEntropySection.html, /v20260925_101010/);
  page.setRoute('/api/predictions', {
    body: { ...PRED_BT, version: 'v20260926_090000', cross_entropy: { status: '矩阵奇异' } } });
  await page.tick();
  assert.match(page.notes.crossEntropySection.html, /v20260926_090000/,
              '刷新只刷了别处，交叉熵还印着上一轮的出处');
  assert.match(page.notes.crossEntropySection.html, /矩阵奇异/);
});
