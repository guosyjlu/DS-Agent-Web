// markdown-it 15.0.3 (npm browser build, MIT). Treat both agents and uploads as untrusted text.
const prose = (() => {
  const md = window.markdownit({html: false, breaks: true});
  const rules = md.renderer.rules;
  const escapeHtml = md.utils.escapeHtml;
  md.validateLink = url => /^(?:https?:\/\/|mailto:)/i.test(url);
  rules.link_open = (tokens, index, options, env, renderer) => {
    const token = tokens[index];
    token.attrSet('target', '_blank');
    token.attrSet('rel', 'noopener noreferrer');
    return renderer.renderToken(tokens, index, options);
  };
  // Display alt text without automatically fetching images from message URLs.
  rules.image = (tokens, index) => escapeHtml(tokens[index].content);
  rules.table_open = () => '<div class="mdTable" tabindex="0" role="region" aria-label="Table"><table>';
  rules.table_close = () => '</table></div>';
  rules.fence = rules.code_block = (tokens, index) => {
    const {info, content} = tokens[index];
    const language = info.trim().split(/\s+/, 1)[0] || 'Code';
    return '<div class="mdCode"><div class="mdCodeBar"><span>' + escapeHtml(language) + '</span>' +
      '<button type="button" class="copyCode" aria-live="polite">Copy code</button></div>' +
      '<pre tabindex="0"><code>' + escapeHtml(content) + '</code></pre></div>';
  };

  // The experiment view refreshes on every poll, even when replies have not changed.
  const cache = new Map();
  let size = 0;
  return value => {
    const source = String(value ?? '');
    if (cache.has(source)) return cache.get(source);
    const html = md.render(source);
    const cost = source.length + html.length;
    if (cost <= 500000) {
      if (size + cost > 1000000 || cache.size >= 128) {
        cache.clear();
        size = 0;
      }
      cache.set(source, html);
      size += cost;
    }
    return html;
  };
})();

document.addEventListener('click', async event => {
  const button = event.target.closest('.copyCode');
  if (!button) return;
  const code = button.closest('.mdCode').querySelector('code');
  try {
    await navigator.clipboard.writeText(code.textContent);
    button.textContent = 'Copied';
  } catch {
    const selection = window.getSelection();
    selection.selectAllChildren(code);
    button.textContent = 'Press Ctrl/Cmd+C';
  }
  clearTimeout(button.resetTimer);
  button.resetTimer = setTimeout(() => { button.textContent = 'Copy code'; }, 2000);
});
