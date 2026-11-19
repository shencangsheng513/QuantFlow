/**
 * 看板页内脚本的**行为**测试装置（真 JS 引擎跑 dashboard/index.html 里那份源码）。
 *
 * 为什么要有这个文件：Python 侧能证明接口返回了哪些键，证明不了**屏幕上那句话**。
 * 而"在 HTML 里 grep 到某个字符串"只证明字在，不证明那条分支真会把这句话写进容器。
 * 唯一分得出的是把页内脚本原样抽出来跑一次、再读它写进 DOM 的字符串。
 *
 * 本文件只有装置，没有现网数据替身：各守卫自带自己的 payload 表（见 dashboard_identity.test.mjs
 * 与 dashboard_featimp.test.mjs），因为装置一旦分叉成两份，修了一处另一处会静默用旧口径。
 *
 * 不起服务、不开端口：最小 DOM/fetch 替身；setInterval 被换成"记下回调"，
 * 所以"第一轮成功、第二轮接口坏了"能在同一个页面实例里演。
 */

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';

const TPL = path.resolve(import.meta.dirname, '..', '..', 'dashboard', 'index.html');
const SRC = fs.readFileSync(TPL, 'utf8');
const BODY = SRC.match(/<script>([\s\S]*?)<\/script>/);
assert.ok(BODY, 'dashboard/index.html 里找不到 <script> 段——页内脚本搬家了，这条装置要跟一眼它落哪了');

/** 页内脚本要交出来的函数。少一个，用到它的守卫会当场 undefined。 */
const EXPORTS = ['loadData', 'loadActive', 'loadPredictions', 'loadModels', 'loadPending',
  'loadBacktest', 'loadFeatureImportance', 'featImpVerdict', 'review', 'renderHistory',
  'renderPredictions', 'note', 'readErr', 'kept', 'esc', 'hhmm', 'lastOk'];

export class FakeEl {
  constructor(id) {
    this.id = id; this._html = ''; this.textContent = '';
    this.className = ''; this.value = ''; this.dataset = {}; this.style = {};
    this.classList = { add() {}, remove() {}, contains: () => false };
  }
  set innerHTML(v) { this._html = String(v); }
  get innerHTML() { return this._html; }
  addEventListener() {}
  appendChild() {}
  querySelectorAll(sel) {
    // 从自己 _html 里抠出带 data-id 的按钮替身
    const re = new RegExp(sel.replace('.', '\\.') + '[^>]*data-id="([^"]+)"[^>]*data-label="([^"]*)"', 'g');
    return [...this._html.matchAll(re)].map(m => {
      const el = new FakeEl(sel + ':' + m[1]);
      el.dataset.id = m[1];
      el.dataset.label = m[2];
      return el;
    });
  }
}

export const flush = async () => {
  for (let i = 0; i < 8; i += 1) await new Promise(r => setImmediate(r));
};

/**
 * 造一个 loadPage：defaults 是这一页的"一切正常"payload 表（会被深拷贝，改不脏）。
 * routes 覆盖同名键；值是 Error 实例时让 fetch 抛出（演网络断了）。
 */
export function makeLoader(defaults) {
  return async function loadPage(routes = {}) {
    const table = Object.assign({}, JSON.parse(JSON.stringify(defaults || {})), routes);
    const els = new Map();
    const alerts = [];
    const posts = [];
    let tickFn = null;

    globalThis.document = {
      getElementById(id) {
        if (!els.has(id)) els.set(id, new FakeEl(id));
        return els.get(id);
      },
      querySelector() { return new FakeEl('qs'); },
      querySelectorAll() { return []; },
      addEventListener() {},
      createElement() { return new FakeEl('created'); },
      body: new FakeEl('body'),
    };
    globalThis.alert = (m) => alerts.push(String(m));
    globalThis.setInterval = (fn) => { tickFn = fn; return 1; };
    globalThis.setTimeout = (fn) => { fn(); return 1; };
    globalThis.fetch = async (url, opts) => {
      const r = table[url];
      if (r instanceof Error) throw r;
      if (r === undefined) return { ok: false, status: 404, json: async () => ({}) };
      if (opts && String(opts.method || 'GET').toUpperCase() !== 'GET') {
        posts.push({ url, body: JSON.parse(opts.body) });
      }
      const status = r.status === undefined ? 200 : r.status;
      return { ok: status >= 200 && status < 300, status, json: async () => r.body };
    };

    // 页内脚本原样执行；尾部 return 把它的函数交出来，好单独调某一个
    const src = BODY[1] + '\n;return {' + EXPORTS.map(k => k + ': typeof ' + k + ' === "undefined" ? null : ' + k).join(', ') + '};';
    const fns = await (new Function('document', 'fetch', 'alert', 'console', 'setInterval', 'setTimeout', src))(
      globalThis.document, globalThis.fetch, globalThis.alert, globalThis.console,
      globalThis.setInterval, globalThis.setTimeout);
    await flush();

    const snapshot = () => {
      const out = {};
      for (const [k, v] of els) out[k] = { text: v.textContent, html: v.innerHTML, cls: v.className };
      return out;
    };
    return {
      alerts, posts, fns,
      get notes() { return snapshot(); },
      setRoute(url, route) { table[url] = route; },
      async tick() { if (tickFn) await tickFn(); await flush(); },
    };
  };
}
