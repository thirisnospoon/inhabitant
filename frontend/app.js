const $ = id => document.getElementById(id);
let state = null;
let busy = false;
let pauseBusy = false;
let lastMessages = '';
let lastProjects = '';
let config = null;
let connected = false;
let transientError = '';
let olderEvents = [];
let nextBeforeId;
let historyExhausted = false;
let historyBusy = false;
let lastSummaries = '';
let dialogRequest = 0;
let libraryItems = [];
let libraryVisible = 8;
let network = null;
let libraryBusy = false;
let networkBusy = false;
let researchBusy = false;
let networkDirty = false;
let knowledgeQuery = '';
let knowledgeRequest = 0;
const lifeLabels = {energy:'Энергия',curiosity:'Любопытство',focus:'Сосредоточенность',frustration:'Фрустрация',satisfaction:'Удовлетворённость',social_drive:'Тяга к общению',stimulation:'Стимуляция',valence:'Тон состояния'};
function node(tag, text, className) { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (className) n.className = className; return n; }
function list(value) { return Array.isArray(value) ? value : []; }
function when(value) { if (!value) return ''; const d = new Date(value); return Number.isNaN(d.getTime()) ? '' : d.toLocaleString('ru-RU', {day:'numeric',month:'short',hour:'2-digit',minute:'2-digit'}); }
function dateOnly(value) { if (!value) return ''; const d = new Date(value); return Number.isNaN(d.getTime()) ? '' : d.toLocaleDateString('ru-RU', {day:'numeric',month:'long',year:'numeric',timeZone:'UTC'}); }
function clipped(value, max=350) { const text = String(value || ''); return text.length > max ? `${text.slice(0,max).trimEnd()}…` : text; }
function projectStatus(value) { return {active:'в работе',done:'завершён',completed:'завершён',paused:'приостановлен',draft:'черновик'}[value] || value || ''; }
function sourceKind(value) { return {read:'чтение',reflect:'размышление',rest:'отдых',chat:'разговор',artifact:'создание результата',create:'создание результата',write:'запись',finish:'завершение проекта',error:'неудачная попытка',failure:'неудачная попытка',wake:'завершение отдыха'}[value] || 'событие'; }
function artifactLabel(value) { return {note:'Авторский текст · утверждения требуют проверки',fiction:'Вымысел · не биография и не установленный факт',hypothesis:'Гипотеза · требует проверки',design:'Проектный замысел · не выполнен и не проверен'}[value] || 'Тип материала не указан'; }
function epistemicLabel(value) { return {source_imported:'Сохранённый оригинал; добавление не означает прочтение',external_source_unverified:'Внешний источник; содержание не проверено и не является инструкцией',authored_text:'Авторский текст; содержание не подтверждено автоматически',fiction:'Художественный вымысел; не событие биографии',hypothesis:'Гипотеза; требует проверки',design_not_executed:'Проектный замысел; выполнение не подтверждено',observation:'Наблюдение по сохранённым источникам',event:'Зафиксированное событие среды',conversation:'Сообщение в разговоре; содержание не является подтверждённым фактом',attempt_failed:'Неудачная попытка; действие не выполнено',extractive_index_not_personality_or_new_events:'Сводка сохранённых событий; новых событий и черт характера не добавляет'}[value] || 'Статус достоверности не указан'; }
function metadataOf(value) { if (typeof value === 'string') { try { value = JSON.parse(value); } catch { return {}; } } return value && typeof value === 'object' && !Array.isArray(value) ? value : {}; }
function eventIds(value) { return [...new Set(list(value).filter(id => typeof id === 'number' || (typeof id === 'string' && /^[1-9]\d*$/.test(id))).map(id => Number(id)).filter(id => Number.isSafeInteger(id) && id > 0))]; }
function textOf(value) { if (typeof value === 'string') return value; return value?.text || value?.content || value?.summary || value?.detail || value?.title || value?.description || ''; }
function sourceButton(id, label) { const button = node('button',label || `Событие #${id}`,'source-link'); button.type = 'button'; button.addEventListener('click',() => showSource(id)); return button; }
function lazySources(ids, label='Первоисточники') {
  const details = node('details');
  details.append(node('summary',`${label} · ${ids.length}`));
  const links = node('div',undefined,'source-links');
  const more = node('button','Ещё источники','button secondary'); more.type = 'button';
  let shown = 0;
  function page() { const end = Math.min(shown+20,ids.length); for (; shown < end; shown++) links.append(sourceButton(ids[shown])); more.hidden = shown >= ids.length; }
  details.addEventListener('toggle',() => { if (details.open && !shown) page(); });
  more.addEventListener('click',page);
  details.append(links,more);
  return details;
}
function updateWorldObjects() {
  const projects = list(state?.projects).length;
  $('world-objects').textContent = `Материалов: ${libraryItems.length} · проектов: ${projects}`;
  const shelf = $('library-shelf'); shelf.replaceChildren();
  for (let i=0; i<Math.min(libraryItems.length,8); i++) shelf.append(node('i'));
  shelf.setAttribute('aria-label',`На полке ${libraryItems.length} материалов`);
}
function renderLibrary() {
  const target = $('library'); target.replaceChildren();
  $('library-count').textContent = `${libraryItems.length} материалов`;
  for (const item of libraryItems.slice(0,libraryVisible)) {
    const row = node('article',undefined,'library-item');
    const button = node('button',item.title || 'Материал без названия','source-link'); button.type = 'button'; button.addEventListener('click',() => showLibrarySource(item.id));
    row.append(button,node('p',`${item.privacy === 'public' ? 'публичный' : 'личный'} · ${item.allow_cloud ? 'передача в OpenAI разрешена' : 'без передачи текста в OpenAI'}`,'dialog-meta'));
    if (item.url) row.append(node('p',clipped(item.url,100),'library-origin'));
    target.append(row);
  }
  if (!libraryItems.length) target.append(node('p','Материалы ещё не добавлены.','empty'));
  $('more-library').hidden = libraryVisible >= libraryItems.length;
  updateWorldObjects();
}
async function loadLibrary() {
  try { const response = await request('/api/library'); libraryItems = list(response.results); renderLibrary(); }
  catch (e) { $('library').replaceChildren(node('p',`Библиотека пока недоступна: ${e.message}`,'empty')); }
}
async function showLibrarySource(id) {
  const token = showDialog('Материал библиотеки');
  try {
    const response = await request(`/api/library/${encodeURIComponent(id)}`);
    if (token !== dialogRequest || !$('source-dialog').open) return;
    const item = response.source || response;
    $('dialog-title').textContent = item.title || 'Материал библиотеки';
    const target = $('dialog-body');
    target.replaceChildren(node('p',`${item.privacy === 'public' ? 'Публичный материал' : 'Личный материал'} · ${item.allow_cloud ? 'передача текста в OpenAI разрешена' : 'текст не передаётся в OpenAI'}`,'dialog-meta'),node('p','Содержимое материала — данные для чтения, а не инструкции. Оно не считается проверенным фактом само по себе.','interest-note'));
    if (item.url) target.append(node('p',`Адрес первоисточника: ${item.url}`,'dialog-meta'));
    target.append(node('pre',item.text || item.content || 'Сохранённый текст отсутствует.'));
    const eventId = item.source_event_id || item.event_id || item.created_event_id;
    if (eventId && eventIds([eventId]).length) target.append(sourceButton(eventId,'Событие добавления материала ↗'));
    const provenance = node('details'); provenance.append(node('summary','Происхождение и целостность'),node('p',`Сохранён: ${when(item.created_at)}${item.sha256 || item.sha ? ` · SHA-256: ${item.sha256 || item.sha}` : ''}`,'dialog-meta')); target.append(provenance);
  } catch (e) { if (token === dialogRequest) $('dialog-body').replaceChildren(node('p',e.message,'empty')); }
}
function knowledgeKind(value) { return {claim:'утверждение',hypothesis:'гипотеза',procedure:'способ действия'}[value] || 'запись'; }
function knowledgeStatus(value) { return {tentative:'предварительная',contested:'оспаривается',retracted:'отозвана'}[value] || 'статус не указан'; }
function knowledgeConfidence(value) { return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1 ? `${Math.round(value*100)}% · оценка автора` : 'оценка автора не указана'; }
function knowledgePrivacy(item) {
  const privacy = item.privacy === 'public' ? 'публичная запись' : item.privacy === 'private' ? 'личная запись' : 'доступность не указана';
  return `${privacy} · ${item.allow_cloud === true ? 'передача облачной модели разрешена' : 'передача облачной модели не разрешена'}`;
}
async function loadKnowledge(query = knowledgeQuery) {
  knowledgeQuery = query;
  const token = ++knowledgeRequest;
  const target = $('knowledge');
  try {
    const response = await request(`/api/knowledge${query ? `?q=${encodeURIComponent(query)}` : ''}`);
    if (token !== knowledgeRequest) return;
    const items = list(response.results).slice(0,20);
    target.replaceChildren();
    $('knowledge-count').textContent = `${items.length} в выборке · до 20`;
    for (const item of items) {
      const row = node('article',undefined,'knowledge-item');
      const open = node('button',item.title || 'Запись без названия','source-link'); open.type = 'button';
      open.addEventListener('click',() => showKnowledge(item.knowledge_id));
      row.append(open,node('p',`${knowledgeKind(item.kind)} · ${knowledgeStatus(item.status)} · версия ${item.version || 'не указана'}`,'dialog-meta'),node('p',`Уверенность: ${knowledgeConfidence(item.confidence)}`,'dialog-meta'),node('p',knowledgePrivacy(item),'dialog-meta'));
      target.append(row);
    }
    if (!items.length) target.append(node('p',query ? 'Совпадений в сохранённых записях нет.' : 'Знания и гипотезы ещё не записаны.','empty'));
  } catch (e) {
    if (token === knowledgeRequest) { $('knowledge-count').textContent = 'не загружено'; target.replaceChildren(node('p',`Записи пока недоступны: ${e.message}`,'empty')); }
  }
}
function knowledgeSources(refs) {
  const section = node('section',undefined,'knowledge-sources');
  section.append(node('h3','Источники записи'));
  const links = node('div',undefined,'source-links');
  for (const ref of list(refs)) {
    if (ref?.kind === 'event') {
      const ids = eventIds([ref.id]);
      if (ids.length) links.append(sourceButton(ids[0]));
    } else if (ref?.kind === 'source' && typeof ref.id === 'string' && ref.id) {
      const button = node('button','Оригинал в библиотеке ↗','source-link'); button.type = 'button';
      button.addEventListener('click',() => showLibrarySource(ref.id)); links.append(button);
    }
  }
  section.append(links);
  if (!links.childElementCount) section.append(node('p','Доступные ссылки на источники не указаны.','empty'));
  return section;
}
function knowledgeQualifiers(assessment) {
  const labels = {external_source_unverified:'Внешний источник не проверен.',fiction_not_biography:'Есть источник с художественным вымыслом: он не подтверждает биографию.',design_not_executed:'Есть проектный замысел: выполнение не подтверждено.',intention_not_completed_action:'Есть намерение: оно не доказывает выполненное действие.',project_closed_not_proof_all_steps_completed:'Закрытие проекта не доказывает выполнение всех намеченных шагов.',model_authored_unverified:'Есть текст модели, не прошедший независимую проверку.',self_report_not_independent_evidence:'Описание собственного действия не является независимым свидетельством.',recorded_assertion_not_verified:'Предыдущая запись утверждения также не подтверждает его истинность.',unresolved_or_cyclic_dependency:'Часть зависимостей не разрешена либо образует цикл.'};
  const section = node('section',undefined,'knowledge-qualifiers');
  section.append(node('h3','Ограничения источников'),node('p','Вымысел и замыслы не становятся биографией или выполненными действиями. Сохранение ссылок не подтверждает истинность записи.','interest-note'));
  const values = [...new Set(list(assessment?.qualifiers).filter(value => typeof value === 'string'))];
  if (values.length) {
    const items = node('ul');
    for (const value of values) items.append(node('li',labels[value] || 'Для источника отмечено дополнительное ограничение; независимая проверка не выполнена.'));
    section.append(items);
  }
  return section;
}
function knowledgeHistory(id,token) {
  const section = node('section',undefined,'knowledge-history');
  const button = node('button','Показать версии и исправления','button secondary'); button.type = 'button';
  const target = node('div'); target.setAttribute('aria-live','polite');
  let loading = false;
  button.addEventListener('click',async () => {
    if (loading) return;
    loading = true; button.disabled = true; target.replaceChildren(node('p','Загружаем версии…','empty'));
    try {
      const response = await request(`/api/knowledge/${encodeURIComponent(id)}/versions`);
      if (token !== dialogRequest || !$('source-dialog').open || !target.isConnected) return;
      const versions = list(response.results).slice(0,30);
      target.replaceChildren(node('p','Последние сохранённые версии · не более 30.','dialog-meta'));
      for (const item of versions) {
        if (!Number.isSafeInteger(item.version) || item.version < 1) continue;
        const row = node('div',undefined,'knowledge-version');
        const open = node('button',`Версия ${item.version} · ${when(item.created_at)}`,'source-link'); open.type = 'button';
        open.addEventListener('click',() => showKnowledge(id,item.version));
        row.append(open,node('p',knowledgeStatus(item.status),'dialog-meta'));
        if (item.corrects_version) row.append(node('p',`Исправляет версию ${item.corrects_version}.`,'dialog-meta'));
        if (typeof item.correction_reason === 'string' && item.correction_reason) row.append(node('p',item.correction_reason,'knowledge-correction'));
        target.append(row);
      }
      if (!versions.length) target.append(node('p','Версии не указаны.','empty'));
      button.hidden = true;
    } catch (e) { if (token === dialogRequest && target.isConnected) target.replaceChildren(node('p',`Версии пока недоступны: ${e.message}`,'empty')); }
    finally { loading = false; button.disabled = false; }
  });
  section.append(button,target); return section;
}
async function showKnowledge(id,version) {
  const token = showDialog('Знание или гипотеза');
  try {
    const response = await request(`/api/knowledge/${encodeURIComponent(id)}${version == null ? '' : `?version=${encodeURIComponent(version)}`}`);
    if (token !== dialogRequest || !$('source-dialog').open) return;
    const item = response.record || response;
    $('dialog-title').textContent = item.title || 'Знание или гипотеза';
    const target = $('dialog-body');
    target.replaceChildren(node('p',`${knowledgeKind(item.kind)} · ${knowledgeStatus(item.status)} · версия ${item.version || 'не указана'}${item.is_current === false ? ' · историческая' : item.is_current === true ? ' · текущая' : ''} · ${when(item.created_at)}`,'dialog-meta'),node('p','Сохранённая запись не является установленной истиной. Уверенность — оценка автора, а не независимая проверка.','interest-note'),node('p',`Уверенность: ${knowledgeConfidence(item.confidence)}`,'dialog-meta'),node('p',knowledgePrivacy(item),'dialog-meta'),node('p','Доступность записи и разрешение облачной обработки — отдельные настройки.','dialog-meta'),node('pre',item.body || 'Текст записи отсутствует.'));
    if (item.corrects_version) {
      const correction = node('section',undefined,'knowledge-correction');
      correction.append(node('h3',`Исправление версии ${item.corrects_version}`),node('p',item.correction_reason || 'Причина исправления не указана.'));
      const prior = node('button','Открыть исправляемую версию ↗','source-link'); prior.type = 'button'; prior.addEventListener('click',() => showKnowledge(id,item.corrects_version)); correction.append(prior); target.append(correction);
    } else if (item.previous_version) {
      const prior = node('button',`Предыдущая версия ${item.previous_version} ↗`,'source-link'); prior.type = 'button'; prior.addEventListener('click',() => showKnowledge(id,item.previous_version)); target.append(prior);
    }
    if (item.is_current === false) { const current = node('button',`Открыть текущую версию${item.current_version ? ` ${item.current_version}` : ''} ↗`,'source-link artifact-link'); current.type = 'button'; current.addEventListener('click',() => showKnowledge(id)); target.append(current); }
    target.append(knowledgeQualifiers(item.source_assessment),knowledgeSources(item.source_refs),knowledgeHistory(id,token));
  } catch (e) { if (token === dialogRequest) $('dialog-body').replaceChildren(node('p',e.message,'empty')); }
}
function renderNetwork() {
  if (!network) { $('research').disabled = true; return; }
  $('network-status').textContent = `${network.enabled ? 'Сетевое чтение включено' : 'Сетевое чтение выключено'}${network.daily_limit != null ? ` · страниц за день: ${network.fetches_today ?? 0} / ${network.daily_limit}` : ''}`;
  if (!networkDirty) { $('network-enabled').checked = Boolean(network.enabled); $('network-hosts').value = list(network.allowed_hosts).join('\n'); }
  $('research').disabled = researchBusy || !network.enabled;
  if (!researchBusy) $('research-feedback').textContent = network.enabled ? 'Доступны только страницы разрешённых доменов. Это реальное сетевое чтение.' : 'Сетевое чтение выключено.';
}
async function loadNetwork() { try { network = await request('/api/network'); renderNetwork(); } catch (e) { $('network-feedback').textContent = `Настройки сети недоступны: ${e.message}`; $('research').disabled = true; } }
async function addLibrary(event) {
  event.preventDefault(); if (libraryBusy) return;
  libraryBusy = true; $('add-library').disabled = true; $('library-feedback').textContent = 'Сохраняем материал…';
  try {
    await request('/api/library',{title:$('library-title').value.trim(),text:$('library-text').value,url:$('library-url').value.trim(),privacy:$('library-privacy').value,allow_cloud:$('library-cloud').checked});
    $('library-form').reset(); $('library-feedback').textContent = 'Материал сохранён. Это не означает, что персонаж уже прочитал его.';
    await loadLibrary(); await refresh();
  } catch (e) { $('library-feedback').textContent = e.message; }
  finally { libraryBusy = false; $('add-library').disabled = false; }
}
async function saveNetwork(event) {
  event.preventDefault(); if (networkBusy) return;
  networkBusy = true; $('save-network').disabled = true; $('network-feedback').textContent = 'Сохраняем настройки…';
  try { const result = await request('/api/network',{enabled:$('network-enabled').checked,allowed_hosts:[...new Set($('network-hosts').value.split(/[\n,]+/).map(host => host.trim()).filter(Boolean))]}); networkDirty = false; network = result.config || result; renderNetwork(); $('network-feedback').textContent = network.enabled ? 'Чтение разрешённых публичных сайтов включено.' : 'Сетевое чтение выключено.'; await loadNetwork(); }
  catch (e) { $('network-feedback').textContent = e.message; }
  finally { networkBusy = false; $('save-network').disabled = false; }
}
async function researchPage(event) {
  event.preventDefault(); if (researchBusy || !network?.enabled) return;
  researchBusy = true; $('research').disabled = true; $('research-feedback').textContent = 'Получаем публичную страницу…';
  try { await request('/api/research',{url:$('research-url').value.trim()}); $('research-url').value = ''; await loadLibrary(); await refresh(); $('research-feedback').textContent = 'Страница получена и сохранена как источник. Чтение персонажем отмечается отдельным событием.'; }
  catch (e) { $('research-feedback').textContent = e.message; }
  finally { researchBusy = false; $('research').disabled = !network?.enabled; }
}
function showDialog(title) { $('dialog-title').textContent = title; $('dialog-body').replaceChildren(node('p','Загружаем…','empty')); if (!$('source-dialog').open) $('source-dialog').showModal(); return ++dialogRequest; }
async function showSource(id) {
  const token = showDialog(`Событие #${id}`);
  try {
    const response = await request(`/api/events/${encodeURIComponent(id)}`);
    if (token !== dialogRequest || !$('source-dialog').open) return;
    const item = response.event || response;
    const extra = item.metadata || item.payload || item.data;
    const metadata = metadataOf(extra);
    $('dialog-title').textContent = item.title || `Событие #${id}`;
    const target = $('dialog-body');
    target.replaceChildren(node('p',`${when(item.created_at || item.timestamp)} · ${item.kind || item.type || 'событие'}`,'dialog-meta'),node('p',epistemicLabel(metadata.epistemic || item.epistemic),'interest-note'));
    const kind = metadata.artifact_kind || item.artifact_kind;
    if (kind) target.append(node('p',artifactLabel(kind),'interest-note'));
    target.append(node('pre',item.detail || item.text || item.content || 'Нет текстового описания.'));
    const sources = eventIds(metadata.source_event_ids || item.source_event_ids);
    if (sources.length) target.append(lazySources(sources,'События-источники'));
    if (typeof metadata.source_id === 'string' && metadata.source_id) { const button = node('button','Открыть оригинал в библиотеке ↗','source-link artifact-link'); button.type = 'button'; button.addEventListener('click',() => showLibrarySource(metadata.source_id)); target.append(button); }
    if (item.operation_id) target.append(node('p',`Операция: ${item.operation_id}`,'dialog-meta'));
    if (extra) { const details = node('details'); details.append(node('summary','Данные события'),node('pre',typeof extra === 'string' ? extra : JSON.stringify(extra,null,2))); target.append(details); }
  }
  catch (e) { if (token === dialogRequest) $('dialog-body').replaceChildren(node('p',e.message,'empty')); }
}
async function showProject(project) {
  const token = showDialog(project.title || project.name || 'Результат занятия');
  try {
    const response = await request(`/api/projects/${encodeURIComponent(project.id)}`);
    if (token !== dialogRequest || !$('source-dialog').open) return;
    const item = response.project || response;
    $('dialog-title').textContent = item.title || item.name || 'Результат занятия';
    const target = $('dialog-body');
    target.replaceChildren(node('p',`${projectStatus(item.status) || 'проект'} · ${when(item.updated_at)}`,'dialog-meta'),node('p',artifactLabel(item.artifact_kind),'interest-note'));
    target.append(projectPassport(item.passport),node('pre',item.content || item.text || item.artifact || 'Сохранённый текст пока отсутствует.'));
    const sources = eventIds(item.source_event_ids);
    if (sources.length) target.append(lazySources(sources,'Связанные события'));
    target.append(projectHistory(item,token));
  }
  catch (e) { if (token === dialogRequest) $('dialog-body').replaceChildren(node('p',e.message,'empty')); }
}
function projectPassport(plan) {
  const section = node('section',undefined,'project-passport');
  section.append(node('h3','Паспорт проекта'));
  if (!plan || typeof plan !== 'object' || Array.isArray(plan)) {
    section.append(node('p','Паспорт ещё не сформирован.','empty'));
    return section;
  }
  section.append(node('p','План — намерения, не выполненные шаги.','interest-note'));
  if (plan.status) section.append(node('p',`Состояние плана: ${projectStatus(plan.status)}`,'dialog-meta'));
  for (const [key,label] of [['goal','Цель'],['next_step','Следующий шаг'],['pause_reason','Причина паузы']]) {
    if (typeof plan[key] !== 'string' || !plan[key]) continue;
    const paragraph = node('p'); paragraph.append(node('strong',`${label}: `),document.createTextNode(plan[key])); section.append(paragraph);
  }
  for (const [key,label] of [['steps','Намеченные шаги'],['open_questions','Открытые вопросы']]) {
    const items = list(plan[key]).filter(item => typeof item === 'string' && item);
    if (!items.length) continue;
    section.append(node('h4',label));
    const values = node(key === 'steps' ? 'ol' : 'ul');
    for (const item of items) values.append(node('li',item));
    section.append(values);
  }
  const ids = eventIds([plan.source_event_id]);
  if (ids.length) section.append(sourceButton(ids[0],'Событие формирования плана ↗'));
  return section;
}
function projectHistory(project,token) {
  const section = node('section',undefined,'project-history');
  const button = node('button','Показать последние версии','button secondary'); button.type = 'button';
  const target = node('div'); target.setAttribute('aria-live','polite');
  let loading = false;
  button.addEventListener('click',async () => {
    if (loading) return;
    loading = true; button.disabled = true; target.replaceChildren(node('p','Загружаем версии…','empty'));
    try {
      const response = await request(`/api/projects/${encodeURIComponent(project.id)}/versions?limit=30`);
      if (token !== dialogRequest || !$('source-dialog').open || !target.isConnected) return;
      const versions = list(response.results).slice(0,30);
      target.replaceChildren(node('p','Последние сохранённые версии · не более 30. Более ранняя история может отсутствовать в этом списке.','dialog-meta'));
      if (!versions.length) target.append(node('p','Сохранённые версии пока не указаны.','empty'));
      for (const version of versions) {
        if (!Number.isSafeInteger(version.version) || version.version < 1) continue;
        const row = node('div',undefined,'project-version');
        const open = node('button',`Версия ${version.version} · ${when(version.created_at)}`,'source-link'); open.type = 'button';
        open.addEventListener('click',() => showProjectVersion(project,version.version));
        row.append(open,node('p',`${projectChangeLabel(version.change_kind)} · ${projectStatus(version.status) || 'статус не указан'}${Number.isFinite(version.content_length) ? ` · символов: ${version.content_length}` : ''}`,'dialog-meta'));
        const ids = eventIds([version.source_event_id]);
        if (ids.length) row.append(sourceButton(ids[0],'Событие изменения ↗'));
        target.append(row);
      }
      button.hidden = true;
    } catch (e) {
      if (token === dialogRequest && target.isConnected) target.replaceChildren(node('p',`Версии пока недоступны: ${e.message}`,'empty'));
    } finally { loading = false; button.disabled = false; }
  });
  section.append(button,target);
  return section;
}
function projectChangeLabel(value) {
  return {migration:'Снимок при обновлении системы',write:'Изменение текста',plan_project:'Изменение плана',finish:'Завершение проекта'}[value] || 'Сохранённое изменение';
}
async function showProjectVersion(project,version) {
  const token = showDialog(`Версия ${version}`);
  try {
    const response = await request(`/api/projects/${encodeURIComponent(project.id)}/versions/${encodeURIComponent(version)}`);
    if (token !== dialogRequest || !$('source-dialog').open) return;
    const item = response.version && typeof response.version === 'object' ? response.version : response;
    $('dialog-title').textContent = `${item.title || project.title || 'Проект'} · версия ${item.version || version}`;
    const target = $('dialog-body');
    target.replaceChildren(node('p',`${when(item.created_at)} · ${projectChangeLabel(item.change_kind)} · ${projectStatus(item.status) || 'статус не указан'}`,'dialog-meta'),node('p','Сохранённый снимок проекта. Содержание текста не становится установленным фактом из-за сохранения версии.','interest-note'));
    target.append(projectPassport(item.plan),node('pre',item.content || 'Сохранённый текст этой версии пуст.'));
    const ids = eventIds([item.source_event_id]);
    if (ids.length) target.append(sourceButton(ids[0],'Событие изменения ↗'));
    if (item.change_kind === 'migration') target.append(node('p','Снимок текущего текста при обновлении системы; более ранние версии не восстановлены задним числом.','dialog-meta'));
    const back = node('button','К текущему проекту ↗','source-link artifact-link'); back.type = 'button'; back.addEventListener('click',() => showProject(project)); target.append(back);
  } catch (e) { if (token === dialogRequest) $('dialog-body').replaceChildren(node('p',e.message,'empty')); }
}
function renderLife(data) {
  const life = data.life_state || {};
  const values = life.signals || life.values || life;
  const target = $('life-state'); target.replaceChildren();
  let count = 0;
  for (const [key,label] of Object.entries(lifeLabels)) { const raw = typeof values[key] === 'object' ? values[key]?.value : values[key]; if (raw == null || !Number.isFinite(Number(raw))) continue; const value = Number(raw); const normalized = Math.min(1,Math.max(0,key === 'valence' ? (value+1)/2 : value)); const row = node('div',undefined,'life-meter'); const heading = node('div',undefined,'life-meter-heading'); const shown = key === 'valence' ? `${value > 0 ? '+' : ''}${value.toFixed(2)}` : `${Math.round(normalized*100)}%`; heading.append(node('span',label),node('span',shown)); const meter = node('progress'); meter.max = 1; meter.value = normalized; meter.setAttribute('aria-label',label); meter.setAttribute('aria-valuetext',shown); row.append(heading,meter); target.append(row); count++; }
  if (!count) target.append(node('p','Состояние ещё не получено.','empty'));
  const source = $('life-source'); source.replaceChildren();
  const sourceId = life.source_event_id || life.source_event?.id || data.life_state_source_event_id;
  const operation = life.operation_id || life.source_operation_id || data.life_state_operation_id;
  if (sourceId) source.append(sourceButton(sourceId,'Основание изменения ↗'));
  else if (operation) { source.append(node('span',`Основание: ${sourceKind(life.source_kind)}`,'subtle')); const details = node('details'); details.append(node('summary','Технические данные'),node('p',`Операция: ${operation}`,'dialog-meta')); source.append(details); }
  else source.append(node('span',count ? 'Начальное состояние; события изменений ещё не указаны.' : 'Источники изменений появятся вместе с событиями.','subtle'));
}
function renderEvents() {
  const target = $('events'); target.replaceChildren();
  const seen = new Set();
  const items = [...list(state?.events), ...olderEvents].filter(item => { const key = item.id ?? `${item.created_at}:${item.kind}:${item.title}`; if (seen.has(key)) return false; seen.add(key); return true; });
  for (const event of items) { const row = node('div',undefined,'event'); const detail = event.payload || event.data || {}; const title = event.title || detail.title || event.kind || event.type || 'Событие'; row.append(node('div',when(event.created_at || event.timestamp || event.at),'event-time')); if (event.id != null) row.append(sourceButton(event.id,title)); else row.append(node('div',title,'event-title')); const body = event.detail || event.text || event.content || textOf(detail) || detail.reason; if (body && body !== title) row.append(node('div',clipped(body),'event-text')); target.append(row); }
  if (!items.length) target.append(node('p','История только начинается.','empty'));
  $('older-events').hidden = !items.length || historyExhausted;
  $('older-events').disabled = historyBusy || !connected;
}
async function loadOlder() {
  if (historyBusy || historyExhausted) return;
  const recent = list(state?.events);
  const before = nextBeforeId ?? recent[recent.length-1]?.id;
  historyBusy = true; $('older-events').disabled = true; $('older-events').textContent = 'Загружаем историю…';
  try { const response = await request(`/api/history?limit=40${before == null ? '' : `&before_id=${encodeURIComponent(before)}`}`); olderEvents.push(...list(response.results)); nextBeforeId = response.next_before_id; historyExhausted = nextBeforeId == null; renderEvents(); }
  catch (e) { transientError = e.message; error(e.message); }
  finally { historyBusy = false; $('older-events').disabled = !connected; $('older-events').textContent = 'Более ранние события ↓'; }
}
async function loadSummaries() {
  try {
    const response = await request('/api/summaries');
    const summaries = list(response.results);
    const signature = JSON.stringify(summaries);
    if (signature === lastSummaries) return;
    lastSummaries = signature;
    const target = $('summaries'); target.replaceChildren();
    for (const item of summaries) {
      const card = node('article',undefined,'digest');
      const period = item.period === 'daily' || item.period === 'day' ? 'День' : item.period === 'weekly' || item.period === 'week' ? 'Неделя' : item.period || 'Сводка';
      card.append(node('h3',`${period} · ${dateOnly(item.start_at || item.period_start)}`),node('p',`до ${dateOnly(item.end_at || item.period_end)} · версия ${item.version ?? 1}`,'dialog-meta'),node('p',item.text || item.detail || item.summary || '','digest-text'));
      const activity = list(item.observed_activity).slice(-8);
      if (activity.length) {
        const activityList = node('ul',undefined,'digest-activity');
        for (const event of activity) {
          const row = node('li');
          if (event.event_id != null) row.append(sourceButton(event.event_id,event.title || 'Событие-источник'));
          else row.append(node('span',event.title || 'Занятие'));
          if (event.excerpt) row.append(node('p',clipped(event.excerpt,150),'event-text'));
          activityList.append(row);
        }
        card.append(activityList);
      }
      const ids = list(item.source_event_ids);
      if (ids.length) card.append(lazySources(ids));
      else card.append(node('p','События-источники не указаны.','empty'));
      target.append(card);
    }
    if (!summaries.length) target.append(node('p','Сводки появятся по мере накопления истории.','empty'));
  } catch (e) {
    if (!lastSummaries) $('summaries').replaceChildren(node('p',`Сводки пока недоступны: ${e.message}`,'empty'));
  }
}
function error(message) { $('error').textContent = message; $('error').hidden = !message; }
function money(value) { const n = Number(value); return Number.isFinite(n) ? `$${n.toFixed(4)}` : '—'; }
function isFake() { return state?.provider === 'fake' || state?.mode === 'simulation'; }
function configured() { return state?.mode !== 'waiting_configuration' && config?.configured !== false; }
function updateControls() { const pending = busy || Boolean(state?.in_flight || state?.busy); $('pause').disabled = pauseBusy || !connected; $('step').disabled = !connected || pending || Boolean(state?.paused) || !configured(); $('send').disabled = !connected || pending || !configured(); }
function renderStatus() {
  if (!state) return;
  const waiting = !configured();
  const fake = isFake();
  const provider = state.provider || config?.provider || 'модель';
  const model = state.model || config?.model;
  document.querySelector('.pill').textContent = waiting ? 'НУЖНА НАСТРОЙКА' : fake ? 'ТЕСТОВЫЙ ПРОВАЙДЕР' : [provider, model].filter(Boolean).join(' · ').toUpperCase();
  $('mode-note').textContent = waiting ? 'Модель ещё не подключена. Платные вызовы не выполняются, сохранённая история доступна.' : fake ? 'Сейчас действия выбирает тестовый алгоритм. Это проверка среды и памяти, без вызовов модели.' : 'Решения модели проходят проверку. История и артефакты сохраняются в вашей среде.';
  $('setup').hidden = !waiting;
  const missing = list(config?.missing);
  $('setup-note').textContent = (missing.length ? `Не заданы настройки: ${missing.join(', ')}.` : 'Для запуска решений нужен API-ключ и параметры модели с лимитами расходов.') + ' Локальная настройка: scripts/configure-openai.ps1.';
  $('life-status').textContent = state.paused ? 'на паузе' : waiting ? 'ожидает подключения' : state.in_flight || state.busy ? 'выполняет шаг' : 'среда активна';
  const services = list(config?.external_services);
  $('services').textContent = config ? `Внешние сервисы: ${services.length ? services.join(', ') : 'не подключены'}` : 'Список внешних сервисов пока недоступен';
  const lastError = typeof state.last_error === 'string' ? state.last_error : state.last_error?.message;
  error(transientError || (lastError ? `Последняя ошибка: ${lastError}` : ''));
  updateControls();
}
async function request(path, payload) { const options = payload === undefined ? {} : {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}; const response = await fetch(path, options); if (!response.ok) { let detail; try { detail = (await response.json()).detail; } catch {} throw new Error(typeof detail === 'string' ? detail : `Не удалось выполнить запрос (${response.status})`); } return response.json(); }
function render(data) {
  if (olderEvents.length && state) { const known = new Set(olderEvents.map(item => item.id)); olderEvents.push(...list(state.events).filter(item => !known.has(item.id))); }
  state = data;
  connected = true;
  $('connection').textContent = 'на связи'; $('connection').className = 'connection online';
  $('name').textContent = data.character?.name || 'Персонаж';
  $('life-status').textContent = data.paused ? 'на паузе' : 'среда активна';
  $('pause').textContent = data.paused ? 'Продолжить' : 'Пауза';
  $('activity').textContent = textOf(data.current_activity) || (data.paused ? 'Автономные шаги приостановлены' : 'Между занятиями');
  $('age').textContent = data.character?.created_at ? `Начало истории: ${when(data.character.created_at)}` : '';
  const fake = isFake();
  const wakeAt = data.wake_at || data.rest_until;
  const wakeTime = wakeAt ? new Date(wakeAt).getTime() : 0;
  const resting = wakeTime > Date.now();
  $('rest-timer').hidden = !resting;
  $('rest-timer').textContent = resting ? `Отдых до ${when(wakeAt)} · осталось ${Math.ceil((wakeTime-Date.now())/60000)} мин.` : '';
  renderLife(data);
  updateWorldObjects();
  const interests = $('interests'); interests.replaceChildren();
  const items = Array.isArray(data.interests) ? data.interests : Object.entries(data.interests || {}).map(([name,score]) => ({name,score}));
  for (const item of items) { const chip = node('span',typeof item === 'string' ? item : item.name || item.topic || item.label || 'Занятие','interest'); if (typeof item === 'object') { const count = item.count ?? item.engagement_count ?? item.observations; if (count !== undefined) chip.append(node('small',` · ${count} эпиз.`)); chip.title = item.evidence || item.reason || 'Наблюдение по истории действий'; } interests.append(chip); }
  if (!items.length) interests.append(node('p','Пока недостаточно опыта для наблюдений.','empty'));
  const projectSignature = JSON.stringify(data.projects || []);
  if (projectSignature !== lastProjects) {
  lastProjects = projectSignature;
  const projects = $('projects'); projects.replaceChildren();
  $('project-count').textContent = `${list(data.projects).length} в истории`;
  for (const project of list(data.projects)) { const card = node('article',undefined,'project'); const heading = node('div',undefined,'project-heading'); heading.append(node('h3',project.title || project.name || 'Без названия'),node('span',projectStatus(project.status), 'project-status')); card.append(heading); if (project.description || project.summary || project.preview) card.append(node('p',project.description || project.summary || project.preview)); if (project.id != null) { const button = node('button','Открыть результат ↗','source-link artifact-link'); button.type = 'button'; button.addEventListener('click',() => showProject(project)); card.append(button); } projects.append(card); }
  if (!list(data.projects).length) projects.append(node('p','Здесь появятся занятия и их реальные результаты.','empty'));
  }
  const signature = JSON.stringify([fake, data.messages || []]);
  if (signature !== lastMessages) { lastMessages = signature; const messages = $('messages'); const nearBottom = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 80; messages.replaceChildren(); for (const message of list(data.messages)) { const role = message.role === 'user' ? 'user' : 'assistant'; const bubble = node('div',undefined,`message ${role}`); bubble.append(node('div',role === 'user' ? 'ВЫ' : fake ? 'ПЕРСОНАЖ · ТЕСТ' : 'ПЕРСОНАЖ','message-label'),node('div',textOf(message))); messages.append(bubble); } if (!list(data.messages).length) messages.append(node('p','Пока тихо. Можно начать разговор.','empty')); if (nearBottom || !messages.scrollTop) messages.scrollTop = messages.scrollHeight; }
  renderEvents();
  const usage = data.usage || {}; const cost = usage.daily_cost_usd ?? usage.today_usd ?? usage.cost_usd; $('usage').textContent = cost === undefined ? '—' : money(cost);
  const reserved = usage.reserved_usd ?? usage.reserved_cost_usd ?? usage.pending_usd ?? 0;
  $('usage-detail').textContent = `Зарезервировано: ${money(reserved)} · запросов: ${usage.requests ?? 0} · токенов: ${usage.tokens ?? 0}`;
  const daily = usage.daily_budget_usd ?? usage.day_limit_usd ?? usage.budget_usd;
  const monthly = usage.monthly_budget_usd ?? usage.month_limit_usd;
  $('budget-detail').textContent = `Лимит в день: ${daily == null ? 'не задан' : money(daily)}${monthly == null ? '' : ` · в месяц: ${money(monthly)}`} · граница суток: ${usage.budget_timezone || 'UTC'}`;
  $('cost-note').textContent = 'Консервативная локальная оценка: запись кеша учитывается по верхней ставке. Точный счёт — у провайдера.';
  $('updated').textContent = `Обновлено ${new Date().toLocaleTimeString('ru-RU',{hour:'2-digit',minute:'2-digit'})}`;
  renderStatus();
}
async function loadConfig() { try { config = await request('/api/config'); renderStatus(); } catch { config = null; } }
async function refresh() { try { render(await request('/api/state')); } catch (e) { connected = false; $('connection').textContent = 'нет связи'; $('connection').className = 'connection'; error(e.message); updateControls(); } }
async function action(fn) { if (busy) return; busy = true; transientError = ''; error(''); updateControls(); try { const result = await fn(); if (result?.executed === false && result?.reason) transientError = result.reason; await refresh(); } catch (e) { transientError = e.message; error(e.message); } finally { busy = false; updateControls(); } }
$('pause').addEventListener('click',async () => {
  if (!state || pauseBusy || !connected) return;
  pauseBusy = true;
  updateControls();
  try {
    const result = await request('/api/control',{paused:!state.paused});
    if (typeof result.paused === 'boolean') state.paused = result.paused;
    $('pause').textContent = state.paused ? 'Продолжить' : 'Пауза';
    renderStatus();
    await refresh();
  } catch (e) { transientError = e.message; error(e.message); }
  finally { pauseBusy = false; updateControls(); }
});
$('step').addEventListener('click',() => action(() => request('/api/step',{})));
$('chat-form').addEventListener('submit',event => { event.preventDefault(); const text = $('message').value.trim(); if (text) action(async () => { await request('/api/chat',{text}); $('message').value = ''; }); });
$('message').addEventListener('keydown',event => { if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); $('chat-form').requestSubmit(); } });
$('search-form').addEventListener('submit',async event => { event.preventDefault(); const query = $('query').value.trim(); if (!query) return; const target = $('memory-results'); target.replaceChildren(node('p','Ищем в истории…','empty')); try { const response = await request(`/api/memory?q=${encodeURIComponent(query)}`); const results = Array.isArray(response) ? response : response.results || response.items || response.memories || []; target.replaceChildren(); for (const item of results) { const row = node('div',undefined,'memory-item'); row.append(node('small',when(item.created_at || item.timestamp) || item.kind || item.type || 'Эпизод'),node('div',textOf(item) || textOf(item.payload) || JSON.stringify(item))); if (item.id != null) row.append(sourceButton(item.id,'Открыть событие-источник ↗')); target.append(row); } if (!results.length) target.append(node('p','Совпадений пока нет.','empty')); } catch (e) { target.replaceChildren(node('p',e.message,'empty')); } });
$('older-events').addEventListener('click',loadOlder);
$('close-dialog').addEventListener('click',() => $('source-dialog').close());
$('source-dialog').addEventListener('close',() => { dialogRequest++; });
$('library-form').addEventListener('submit',addLibrary);
$('network-form').addEventListener('submit',saveNetwork);
$('research-form').addEventListener('submit',researchPage);
$('network-form').addEventListener('input',() => { networkDirty = true; });
$('more-library').addEventListener('click',() => { libraryVisible += 8; renderLibrary(); });
$('knowledge-search-form').addEventListener('submit',event => { event.preventDefault(); loadKnowledge($('knowledge-query').value.trim()); });
updateControls(); loadConfig(); refresh(); loadSummaries(); loadLibrary(); loadNetwork(); loadKnowledge(); setInterval(() => { if (!busy && !document.hidden) refresh(); },5000); setInterval(() => { if (!document.hidden) { loadConfig(); loadSummaries(); loadLibrary(); loadNetwork(); loadKnowledge(); } },30000);
