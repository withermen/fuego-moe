(() => {
  'use strict';

  const PRESETS = {
    turkish: 'Sen yardımcı, net ve Türkçe konuşan bir yapay zeka asistanısın.',
    coder: 'Sen deneyimli bir yazılım mimarı ve kıdemli geliştiricisin. Temiz, güvenli ve iyi yapılandırılmış kod üret.',
    concise: 'Doğrudan konuya gir, gereksiz dolgu cümlelerinden kaçın, kısa ve net yanıtlar ver.'
  };

  const state = {
    conversations: JSON.parse(localStorage.getItem('fuego_convs') || '[]'),
    activeId: null,
    history: [],
    streaming: false
  };

  const $ = id => document.getElementById(id);
  const el = {
    loadBtn: $('loadModelBtn'), loadSpinner: $('loadSpinner'), loadBtnText: $('loadBtnText'),
    hfBtn: $('hfDownloadBtn'), hfBtnText: $('hfBtnText'), dlText: $('dlStatusText'),
    pill: $('engineStatePill'), dot: $('topbarDot'),
    telVram: $('telVram'), telHit: $('telHit'), telExperts: $('telExperts'), telSpeed: $('telSpeed'),
    historyList: $('historyList'), historyCount: $('historyCount'),
    newChatBtn: $('newChatBtn'), presetRow: $('presetRow'), systemPrompt: $('systemPrompt'),
    tempSlider: $('tempSlider'), tempVal: $('tempVal'),
    maxTokensSlider: $('maxTokensSlider'), maxTokensVal: $('maxTokensVal'),
    toolModeToggle: $('toolModeToggle'),
    themeBtn: $('themeBtn'), clearBtn: $('clearBtn'),
    welcome: $('welcomeState'), messages: $('messagesList'), chatScroll: $('chatScroll'),
    chips: $('starterChips'), input: $('userInput'), sendBtn: $('sendBtn'), toast: $('toast')
  };

  function toast(msg) {
    el.toast.textContent = msg;
    el.toast.hidden = false;
    clearTimeout(toast._t);
    toast._t = setTimeout(() => { el.toast.hidden = true; }, 3200);
  }

  async function refreshStatus() {
    try {
      const r = await fetch('/api/status');
      const s = await r.json();
      if (s.loaded && s.engine) {
        el.pill.textContent = 'GPU Aktif';
        el.pill.classList.add('ready');
        el.dot.classList.add('on');
        el.loadBtnText.textContent = 'Model Hazır';
        el.telVram.textContent = `${s.engine.vram_total_mb} MB`;
        el.telHit.textContent = `%${s.engine.cache_hit_rate_pct}`;
        el.telExperts.textContent = `${s.engine.cached_experts} / ${s.engine.max_cached_experts}`;
        el.telSpeed.textContent = s.engine.last_tok_per_s > 0 ? `${s.engine.last_tok_per_s} tok/s` : 'Hazır';
      } else if (s.ready_on_disk) {
        el.pill.textContent = '4-bit Hazır';
        el.pill.classList.remove('ready');
        el.loadBtnText.textContent = "GPU'da Yükle";
      } else if (s.raw_on_disk) {
        el.pill.textContent = 'Dönüştür';
        el.hfBtnText.textContent = "4-bit'e Dönüştür";
      } else {
        el.pill.textContent = 'Model Yok';
        el.hfBtnText.textContent = "Hugging Face'den İndir";
      }

      if (s.download && s.download.phase !== 'idle') {
        el.dlText.hidden = false;
        el.dlText.textContent = s.download.message;
        if (s.download.running) {
          setTimeout(refreshStatus, 2500);
        }
      }
    } catch (_) {}
  }

  function renderHistory() {
    el.historyCount.textContent = String(state.conversations.length);
    if (!state.conversations.length) {
      el.historyList.innerHTML = '<div class="history-empty">Henüz kayıtlı sohbet yok</div>';
      return;
    }
    el.historyList.innerHTML = '';
    for (const c of state.conversations) {
      const item = document.createElement('div');
      item.className = 'history-item' + (c.id === state.activeId ? ' active' : '');
      item.textContent = c.title || 'Yeni Sohbet';
      item.onclick = () => {
        state.activeId = c.id;
        state.history = [...c.messages];
        renderMessages();
        renderHistory();
      };
      el.historyList.appendChild(item);
    }
  }

  function saveConv() {
    if (!state.history.length) return;
    const title = (state.history.find(m => m.role === 'user')?.content || 'Yeni Sohbet').slice(0, 34);
    if (!state.activeId) state.activeId = 'c_' + Date.now();
    const idx = state.conversations.findIndex(c => c.id === state.activeId);
    const rec = { id: state.activeId, title, messages: state.history };
    if (idx >= 0) state.conversations[idx] = rec;
    else state.conversations.unshift(rec);
    localStorage.setItem('fuego_convs', JSON.stringify(state.conversations.slice(0, 40)));
    renderHistory();
  }

  function escHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function formatBubbleHTML(raw) {
    let text = raw || '';
    let html = '';
    const thinkMatch = text.match(/<think>([\s\S]*?)(<\/think>|$)/);
    if (thinkMatch) {
      const thought = thinkMatch[1].trim();
      const closed = thinkMatch[2] === '</think>';
      if (thought || !closed) {
        html += `<details class="think-box"${closed ? '' : ' open'}><summary>${closed ? 'Düşünme Süreci' : 'Düşünüyor...'}</summary><pre>${escHtml(thought)}</pre></details>`;
      }
      text = text.replace(/<think>[\s\S]*?(<\/think>|$)/, '').trimStart();
    }
    const parts = text.split(/```([a-zA-Z0-9_-]*)\n?([\s\S]*?)(?:```|$)/g);
    for (let i = 0; i < parts.length; i += 3) {
      if (parts[i]) html += `<div class="msg-text">${escHtml(parts[i])}</div>`;
      if (i + 2 < parts.length) {
        const lang = parts[i + 1] || 'code';
        const code = parts[i + 2] || '';
        html += `<div class="code-block"><div class="code-head"><span>${escHtml(lang)}</span><button type="button" class="code-copy" onclick="navigator.clipboard.writeText(this.closest('.code-block').querySelector('code').textContent);this.textContent='Kopyalandı';setTimeout(()=>this.textContent='Kopyala',1500)">Kopyala</button></div><pre><code>${escHtml(code)}</code></pre></div>`;
      }
    }
    return html || '<div class="msg-text">...</div>';
  }

  function renderMessages() {
    el.welcome.hidden = state.history.length > 0;
    el.messages.innerHTML = '';
    for (const m of state.history) {
      const div = document.createElement('div');
      div.className = `msg ${m.role}`;
      const b = document.createElement('div');
      b.className = 'msg-bubble';
      if (m.role === 'assistant') b.innerHTML = formatBubbleHTML(m.content);
      else b.textContent = m.content;
      div.appendChild(b);
      el.messages.appendChild(div);
    }
    el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
  }

  async function sendMessage(override) {
    if (state.streaming) return;
    const text = (override ?? el.input.value).trim();
    if (!text) return;
    if (!override) el.input.value = '';

    state.history.push({ role: 'user', content: text });
    const assistantMsg = { role: 'assistant', content: '...' };
    state.history.push(assistantMsg);
    renderMessages();

    state.streaming = true;
    const msgs = [{ role: 'system', content: el.systemPrompt.value.trim() }, ...state.history.slice(0, -1)];
    try {
      const res = await fetch('/v1/chat/completions', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          messages: msgs,
          temperature: parseFloat(el.tempSlider.value),
          max_tokens: parseInt(el.maxTokensSlider.value, 10),
          tool_mode: !!(el.toolModeToggle && el.toolModeToggle.checked),
          stream: true
        })
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || 'Sunucu hatası');
      }
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buf = '';
      assistantMsg.content = '';
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buf += dec.decode(value, { stream: true });
        const lines = buf.split('\n');
        buf = lines.pop() || '';
        for (const line of lines) {
          if (!line.startsWith('data: ')) continue;
          const payload = line.slice(6).trim();
          if (payload === '[DONE]') continue;
          const parsed = JSON.parse(payload);
          if (parsed.error) throw new Error(parsed.error);
          if (parsed.tool_event) {
            const te = parsed.tool_event;
            const note = te.status === 'running' ? `[Arac calisiyor: ${te.name}]\n` : `[Arac tamamlandi: ${te.name}]\n`;
            assistantMsg.content += note;
            el.messages.lastElementChild.querySelector('.msg-bubble').innerHTML = formatBubbleHTML(assistantMsg.content);
            continue;
          }
          const delta = parsed.choices?.[0]?.delta?.content || '';
          if (delta) {
            assistantMsg.content += delta;
            el.messages.lastElementChild.querySelector('.msg-bubble').innerHTML = formatBubbleHTML(assistantMsg.content);
            el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
          }
        }
      }
      saveConv();
      refreshStatus();
    } catch (e) {
      assistantMsg.content = 'Hata: ' + e.message;
      renderMessages();
      toast(e.message);
    } finally {
      state.streaming = false;
    }
  }

  el.loadBtn.onclick = async () => {
    el.loadSpinner.hidden = false;
    el.loadBtnText.textContent = 'Yükleniyor...';
    try {
      const r = await fetch('/api/load', { method: 'POST', body: '{}' });
      const d = await r.json();
      if (!r.ok) throw new Error(d.error || 'Yüklenemedi');
      toast('LFM2.5-24B-A2B GPU üzerinde hazır.');
      refreshStatus();
    } catch (e) {
      toast(e.message);
    } finally {
      el.loadSpinner.hidden = true;
    }
  };

  el.hfBtn.onclick = async () => {
    await fetch('/api/hf/download', { method: 'POST', body: '{}' });
    toast('LFM2.5-24B-A2B hazırlığı başlatıldı...');
    refreshStatus();
  };

  el.newChatBtn.onclick = () => { state.activeId = null; state.history = []; renderMessages(); renderHistory(); };
  el.clearBtn.onclick = () => { state.history = []; renderMessages(); };
  el.themeBtn.onclick = () => {
    const next = document.body.dataset.theme === 'dark' ? 'light' : 'dark';
    document.body.dataset.theme = next;
  };
  el.tempSlider.oninput = () => { el.tempVal.textContent = parseFloat(el.tempSlider.value).toFixed(2); };
  el.maxTokensSlider.oninput = () => { el.maxTokensVal.textContent = el.maxTokensSlider.value; };
  el.presetRow.onclick = e => {
    const b = e.target.closest('.preset');
    if (!b) return;
    el.presetRow.querySelectorAll('.preset').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    el.systemPrompt.value = PRESETS[b.dataset.preset] || '';
  };
  el.chips.onclick = e => {
    const c = e.target.closest('.chip');
    if (c) sendMessage(c.dataset.prompt);
  };
  el.sendBtn.onclick = () => sendMessage();
  el.input.onkeydown = e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
  };

  renderHistory();
  refreshStatus();
})();
