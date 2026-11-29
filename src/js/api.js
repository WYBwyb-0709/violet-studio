/** 前端到主进程的 API 封装（走白名单 IPC，不直连网络）。无后端时走 mock，便于预览 UI。 */
const MOCK = typeof window.violet === 'undefined';

const mockStyles = [
  { key: 'oilbrush', desc: '油画笔触（推荐）：真实笔刷逐层绘制 + 颜料厚涂 + 画布肌理' },
  { key: 'impression', desc: '印象派：碎笔触 + 明亮并列色点' },
  { key: 'watercolor', desc: '水彩：淡彩湿画 + 柔和渗化 + 留纸白' },
  { key: 'ink', desc: '写意水墨(黑白)：概括墨块 + 墨分五色 + 远淡近浓 + 留白' },
  { key: 'ink-color', desc: '写意水墨(彩墨)：淡彩概括 + 墨骨 + 留白' },
  { key: 'anime', desc: '二次元：赛璐璐平涂 + 干净色块边 + 明快通透配色（动画背景感）' },
  { key: 'pencil', desc: '素描：彩色铅笔速写' },
];

async function apiGet(endpoint) {
  if (MOCK) return mockGet(endpoint);
  const r = await window.violet.get(endpoint);
  if (r.status >= 400) throw new Error(r.body?.detail || '请求失败');
  return r.body;
}

async function apiPost(endpoint, body) {
  if (MOCK) return mockPost(endpoint, body);
  const r = await window.violet.post(endpoint, body);
  if (r.status >= 400) throw new Error(r.body?.detail || '请求失败');
  return r.body;
}

function mockGet(endpoint) {
  if (endpoint === '/api/health') return { status: 'ok', version: '0.2.0' };
  if (endpoint === '/api/capabilities') {
    return {
      cpu: 'Intel Xeon 6983P-C', physical_cores: 16, logical_cores: 32,
      ram_available_gb: 100, gpu: null, mode: 'image-styler',
    };
  }
  if (endpoint === '/api/styles') return { styles: mockStyles };
  return {};
}

function mockPost(endpoint, body) {
  if (endpoint === '/api/stylize' || endpoint === '/api/stylize-video') {
    return { task_id: 'mock-' + Date.now() };
  }
  return { ok: true };
}
