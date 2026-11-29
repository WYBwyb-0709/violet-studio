/** UI 交互：主题、状态、风格列表、图片上传、风格化任务、结果下载。 */
(function () {
  const $ = (id) => document.getElementById(id);
  let styles = [];
  let currentStyle = 'oilbrush';
  let srcDataUri = null;
  let resultDataUri = null;
  let inputKind = 'image'; // 'image' | 'video'
  let pollTimer = null;

  function toast(msg, ms = 3200) {
    const t = $('toast');
    t.textContent = msg;
    t.classList.add('show');
    clearTimeout(toast._t);
    toast._t = setTimeout(() => t.classList.remove('show'), ms);
  }

  // ---- 主题 ----
  const THEME_KEY = 'violet-theme';
  function applyTheme(t) {
    document.documentElement.dataset.theme = t;
    $('themeSelect').value = t;
    try { localStorage.setItem(THEME_KEY, t); } catch (_) {}
  }
  applyTheme((() => { try { return localStorage.getItem(THEME_KEY) || 'purple'; } catch (_) { return 'purple'; } })());
  $('themeSelect').addEventListener('change', (e) => applyTheme(e.target.value));

  // ---- 状态 ----
  async function refreshStatus() {
    try {
      if (MOCK) {
        $('statusDot').classList.add('online');
        $('statusText').textContent = '处理引擎已就绪（演示模式）';
        return;
      }
      const s = await window.violet.status();
      $('statusDot').classList.toggle('online', !!s.ready);
      $('statusText').textContent = s.ready ? '处理引擎已就绪' : '处理引擎启动中…';
      const c = await apiGet('/api/capabilities');
      $('hwBadges').innerHTML =
        `<span class="badge">${c.physical_cores || '?'} 核 / ${c.logical_cores || '?'} 线程</span>` +
        `<span class="badge">${c.ram_available_gb || '?'} GB 可用</span>` +
        `<span class="badge good">纯 CPU · 无需显卡</span>`;
    } catch (_) {
      $('statusText').textContent = '处理引擎未连接';
    }
  }
  refreshStatus();

  // ---- 风格列表 ----
  async function loadStyles() {
    try {
      const r = await apiGet('/api/styles');
      styles = r.styles || [];
    } catch (e) {
      toast('风格列表加载失败：' + e.message);
      return;
    }
    const box = $('styleList');
    box.innerHTML = '';
    styles.forEach((s) => {
      const el = document.createElement('button');
      el.className = 'style-card' + (s.key === currentStyle ? ' active' : '');
      el.dataset.key = s.key;
      el.innerHTML = `<strong>${s.key}</strong><span>${s.desc}</span>`;
      el.addEventListener('click', () => selectStyle(s.key));
      box.appendChild(el);
    });
    const s0 = styles.find((x) => x.key === currentStyle);
    if (s0) $('resultHint').textContent = '当前风格：' + s0.desc;
  }
  function selectStyle(key) {
    currentStyle = key;
    document.querySelectorAll('.style-card').forEach((el) => {
      el.classList.toggle('active', el.dataset.key === key);
    });
    $('inkModeWrap').style.display = key === 'ink' ? '' : 'none';
    const s = styles.find((x) => x.key === key);
    if (s) $('resultHint').textContent = '当前风格：' + s.desc;
  }
  loadStyles();

  // ---- 图片 / 视频选择 ----
  function readFile(file) {
    if (!file) { toast('请选择图片或视频文件'); return; }
    const isVideo = file.type.startsWith('video/');
    const isImage = file.type.startsWith('image/');
    if (!isVideo && !isImage) { toast('仅支持图片或视频文件'); return; }
    inputKind = isVideo ? 'video' : 'image';
    $('srcPreview').classList.add('hidden');
    $('srcVideo').classList.add('hidden');
    const reader = new FileReader();
    reader.onload = () => {
      srcDataUri = reader.result;
      if (isVideo) {
        $('srcVideo').src = srcDataUri;
        $('srcVideo').classList.remove('hidden');
        $('outOrig').style.display = 'none';
        $('resultHint').textContent = `已载入视频「${file.name}」，选画风后点「开始转化」（逐帧绘制，请稍候）。`;
      } else {
        $('srcPreview').src = srcDataUri;
        $('srcPreview').classList.remove('hidden');
        $('outOrig').src = srcDataUri;
        $('outOrig').style.display = '';
        $('resultHint').textContent = '已载入图片，选择画风后点「开始转化」。';
      }
      resetResult();
    };
    reader.readAsDataURL(file);
  }
  function resetResult() {
    resultDataUri = null;
    $('btnDownload').disabled = true;
    $('outResult').classList.add('hidden');
    $('outVideo').classList.add('hidden');
    $('outVideo').src = '';
    $('resultCaption').textContent = '风格化';
  }
  $('dropZone').addEventListener('click', () => $('fileInput').click());
  $('fileInput').addEventListener('change', (e) => readFile(e.target.files[0]));
  ['dragover', 'dragenter'].forEach((ev) =>
    $('dropZone').addEventListener(ev, (e) => { e.preventDefault(); $('dropZone').classList.add('drag'); }));
  ['dragleave', 'drop'].forEach((ev) =>
    $('dropZone').addEventListener(ev, (e) => { e.preventDefault(); $('dropZone').classList.remove('drag'); }));
  $('dropZone').addEventListener('drop', (e) => readFile(e.dataTransfer.files[0]));

  // ---- 风格化 ----
  function setProgress(pct, text) {
    $('progressBar').style.width = pct + '%';
    $('progressText').textContent = text;
  }
  function pollTask(id) {
    clearInterval(pollTimer);
    pollTimer = setInterval(async () => {
      try {
        const s = await apiGet('/api/task/' + id);
        setProgress(s.progress || 0, (s.stage || '处理中') + ' ' + (s.progress || 0) + '%');
        if (s.state === 'done') {
          clearInterval(pollTimer);
          $('progressWrap').classList.add('hidden');
          if (s.video) {
            resultDataUri = s.video;
            $('outVideo').src = s.video;
            $('outVideo').classList.remove('hidden');
            $('resultCaption').textContent = `风格化视频 · ${s.meta?.processed_frames || '?'} 帧`;
            $('btnDownload').disabled = false;
            toast(`视频转化完成（${s.meta?.processed_frames || '?'} 帧，${s.elapsed || '?'}s）`);
          } else if (s.image) {
            resultDataUri = s.image;
            $('outResult').src = s.image;
            $('outResult').classList.remove('hidden');
            $('btnDownload').disabled = false;
            toast(`转化完成（${s.elapsed || '?'}s）`);
          }
        } else if (s.state === 'error') {
          clearInterval(pollTimer);
          $('progressWrap').classList.add('hidden');
          toast('转化失败：' + (s.error || '未知错误'));
        }
      } catch (_) { /* 轮询容错 */ }
    }, 500);
  }

  $('btnStylize').addEventListener('click', async () => {
    if (!srcDataUri) { toast('请先选择图片或视频'); return; }
    const style = currentStyle === 'ink' && $('inkMode').value === 'color' ? 'ink-color' : currentStyle;
    $('btnDownload').disabled = true;
    $('progressWrap').classList.remove('hidden');
    setProgress(5, '提交任务…');
    try {
      const isVideo = inputKind === 'video';
      const endpoint = isVideo ? '/api/stylize-video' : '/api/stylize';
      const payload = isVideo ? { video: srcDataUri, style } : { image: srcDataUri, style };
      const r = await apiPost(endpoint, payload);
      if (MOCK || !r.task_id) { toast('演示模式：已收到转化请求（无真实输出）'); return; }
      pollTask(r.task_id);
    } catch (e) {
      $('progressWrap').classList.add('hidden');
      toast('转化失败：' + e.message);
    }
  });

  // ---- 下载 ----
  $('btnDownload').addEventListener('click', () => {
    if (!resultDataUri) return;
    const a = document.createElement('a');
    a.href = resultDataUri;
    const ext = inputKind === 'video' ? 'mp4' : 'png';
    a.download = `violet-${currentStyle}-${Date.now()}.${ext}`;
    a.click();
  });
})();
