"use strict";

const main = document.querySelector("#app");
const modal = document.querySelector("#modal");
const drawer = document.querySelector("#assistant-drawer");
const toast = document.querySelector("#toast");
const state = {
  course: null, project: null, index: 0, route: "home", catalog: [], generation: 0,
  sidebar: !matchMedia("(max-width: 850px)").matches, messages: new Map(), diagnoses: new Map(),
  busy: false, pending: null, failed: null, editor: null, finishDiagnosis: false, stream: null, viewport: null,
};
const escaped = {"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"};
const esc = value => String(value ?? "").replace(/[&<>"']/g, letter => escaped[letter]);
const glyphs = {brand: "✦", back: "←", next: "→", panel: "◫", close: "×", send: "↑", check: "✓", settings: "⚙", docs: "≡", plus: "+", down: "↓", stop: "■"};
const icon = name => `<span class="icon" aria-hidden="true">${glyphs[name]}</span>`;
const brandMark = '<span class="brand-mark" aria-hidden="true">✦</span>';
const brand = `<a class="brand" href="#home">${brandMark}<span>Практикум ИИ</span></a>`;
const stageAt = index => state.course.stages[index];
const stageFields = index => [...stageAt(index).fields, ["reasoning", "Обоснование решения"],
  ...(state.project?.adaptive && index === 4 ? [["test_query", "Проверочный запрос"], ["test_expected", "Признак правильного ответа"]] : []),
  ...(state.project?.adaptive && index === 2 ? [["instruction_rule", "Уточнение автора"]] : [])];
const progress = count => `<progress max="5" value="${count}" aria-label="Пройдено этапов"></progress>`;
const isRows = options => Array.isArray(options?.[0]);
const messageKey = () => `${state.project.id}/${state.index}`;
const busy = () => state.busy ? " disabled" : "";
const button = (label, action, style = "", attrs = "") =>
  `<button type="button" class="button ${style}" data-action="${action}" ${attrs}>${label}</button>`;
const iconButton = (name, action, label, extra = "") =>
  `<button type="button" class="icon-button ${extra}" data-action="${action}" aria-label="${label}" title="${label}">${icon(name)}</button>`;
const fieldsFor = index => state.project.steps[index].draft;
let toastTimer;

class RequestError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.status = status;
  }
}
async function api(path, payload) {
  let result;
  try {
    result = await fetch(path, payload ? {
      method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload),
    } : {});
  } catch {
    throw new RequestError("Связь с приложением прервалась. Попробуйте ещё раз.");
  }
  const data = await result.json().catch(() => null);
  if (!result.ok || !data) throw new RequestError(data?.error ?? "Приложение не ответило. Попробуйте ещё раз.", result.status);
  return data;
}
function notify(text) {
  toast.textContent = text;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toast.hidden = true; }, 3600);
}
function selectOptions(options, selected) {
  return '<option value="">Выберите вариант</option>' + options.map(value =>
    `<option value="${esc(value)}"${value === selected ? " selected" : ""}>${esc(value)}</option>`).join("");
}

function siteHeader() {
  return `<header class="site-top">${brand}<nav aria-label="Навигация" class="row">
    ${state.route === "library" ? '<a class="button ghost" href="#home">Мои проекты</a>' : '<a class="button ghost" href="#library">Учебные материалы</a>'}
  </nav></header>`;
}
function renderCatalog() {
  if (state.route === "library") {
    main.innerHTML = `${siteHeader()}<section class="library"><div class="intro"><h1>Учебные материалы</h1>
    <p class="muted">Короткие объяснения к заданиям и ссылки на источники.</p></div><div class="library-list">
    ${state.catalog.map(item => `<article><h2>${esc(item.title)}</h2><p>${esc(item.content)}</p>
      <p class="muted small">${esc(item.platform ?? "Общие принципы")} · проверено ${esc(item.verified_on)}</p>
      <a class="source-link small" href="${esc(item.url)}" target="_blank" rel="noreferrer">${esc(item.source)}</a>
    </article>`).join("")}</div></section>`;
    return;
  }
  const projects = state.catalog.map(item => {
    const label = !item.level ? "Входная диагностика" : stageAt(item.current)?.title ?? "Обучение завершено";
    return `<article class="project">
      <div><h3>${esc(item.name)}</h3><p class="small muted">${esc(label)}</p></div>
      <div class="project-progress"><span>${item.current} из 5 этапов</span>${progress(item.current)}</div>
      <div class="row"><a class="button" href="#project/${esc(item.id)}">${item.current === 5 ? "Открыть" : "Продолжить"} ${icon("next")}</a>
        ${button("Удалить", "delete-project", "ghost", `data-id="${esc(item.id)}"`)}
      </div>
    </article>`;
  }).join("");
  main.innerHTML = `${siteHeader()}<section class="home">
    <div class="intro"><h1>Создайте своего ИИ-ассистента</h1>
      <p class="muted">Наставник поможет сформулировать идею, написать инструкцию и составить тесты.</p>
      ${button(icon("plus") + "Создать ассистента", "new", "primary")}</div>
    <h2 class="section-title">Мои проекты</h2>
    <div class="project-list">${projects || '<p class="empty muted">Начните с идеи. Первый проект появится здесь.</p>'}</div>
  </section>`;
}
function renderSidebar() {
  const {project, index} = state;
  return `<aside class="sidebar" id="route-panel" ${state.sidebar ? "" : "hidden"}>
    <div class="sidebar-top">${brand}${iconButton("close", "toggle-sidebar", "Свернуть маршрут")}</div>
    <div><a href="#home" class="backlink">${icon("back")} Мои проекты</a><h2 class="project-name">${esc(project.name)}</h2>
      ${progress(project.current)}<div class="small muted">${project.current} из 5 этапов</div></div>
    <nav aria-label="Этапы обучения"><ol class="steps">${project.steps.map((step, i) => {
      const active = !!project.level && index === i && !state.finishDiagnosis;
      const blocked = !project.level || i > project.current;
      const marker = step.status === "accepted" ? '<span class="icon done" aria-label="Завершён">✓</span>'
        : `<span class="icon ${step.status === "stale" ? "changed" : ""}" aria-hidden="true">${i + 1}</span>`;
      return `<li><button class="step ${active ? "active" : ""}" data-stage="${i}" ${blocked ? "disabled" : ""}
        ${active ? 'aria-current="step"' : ""}>${marker}${esc(stageAt(i).title)}
        ${step.status === "stale" ? '<span class="small changed" title="Нужна повторная проверка">↻</span>' : ""}</button></li>`;
    }).join("")}</ol>
    ${project.completed ? button("Итог обучения", "final", "ghost") : ""}</nav>
    <div class="sidebar-foot"><a class="button ghost" href="#library">${icon("docs")} Учебные материалы</a>
      ${button(icon("settings") + "Настройки", "settings", "ghost")}
      ${state.course.model.mode !== "api" ? `<p class="small muted mode-note">${state.course.model.mode === "demo" ? "Деморежим" : "Проверьте настройки модели"}</p>` : ""}
    </div>
  </aside><button type="button" class="sidebar-scrim" data-action="toggle-sidebar" aria-label="Закрыть маршрут" ${state.sidebar ? "" : "hidden"}></button>`;
}
function workspaceHeader() {
  const {project, index} = state;
  const diagnosing = !project.level || state.finishDiagnosis;
  const stage = stageAt(index);
  const title = diagnosing ? "Входная диагностика" : stage?.title ?? "Итог обучения";
  return `<header class="workspace-header">
    <div class="workspace-heading">${iconButton("panel", "toggle-sidebar", "Открыть маршрут", "nav-open")}
    <div>${!diagnosing && stage ? `<div class="stage-meta">Этап ${index + 1} из 5</div>` : ""}
    <h1 tabindex="-1">${esc(title)}</h1>${!diagnosing && stage ? `<p class="small muted stage-goal">${esc(stage.goal)}</p>` : ""}</div></div>
    ${project.level ? button(icon("docs") + "Мой ассистент", "open-drawer", "", 'aria-haspopup="dialog"') : ""}
  </header>`;
}
function diagnosis() {
  if (!state.diagnoses.has(state.project.id)) state.diagnoses.set(state.project.id, {step: 0, values: {}});
  return state.diagnoses.get(state.project.id);
}
function diagnosticSteps() {
  return (state.course.diagnostic_steps ?? []).map(step => {
    if (!step.variants?.length || !state.project) return step;
    const index = parseInt(state.project.id.slice(-4), 16) % step.variants.length;
    return {...step, label: step.variants[index] ?? step.label};
  });
}
function renderDiagnosis() {
  if (state.finishDiagnosis) {
    const level = state.project.level;
    return `<div class="focus-wrap"><section class="diagnostic-card">
      <h2>Ваш уровень · ${esc(level.toLowerCase())}</h2>
      <p>${level === "Начальный" ? "Будем разбирать новые понятия на простых примерах."
        : "Наставник будет подбирать пояснения с учётом вашего опыта."}</p>
      <div>${button("Начать первый этап " + icon("next"), "start-route", "primary")}</div>
    </section></div>`;
  }
  const {step, values} = diagnosis();
  const steps = diagnosticSteps();
  if (!steps.length) return '<p class="focus-wrap">Перезапусти сервер, чтобы открыть новую диагностику.</p>';
  const {key, label, options, lead} = steps[step];
  return `<div class="focus-wrap"><section class="diagnostic-card">
    <p class="small">Вопрос ${step + 1} из ${steps.length}</p>
    ${step === 0 ? '<p>Задам несколько вопросов, чтобы подобрать сложность объяснений.</p>' : ""}
    ${lead ? `<p class="small">${esc(lead)}</p>` : ""}
    <h2 class="question-label" id="diagnostic-question" tabindex="-1">${esc(label)}</h2>
    <form data-form="diagnostic">
      ${options ? `<div class="choices" aria-labelledby="diagnostic-question">${options.map((choice, i) =>
        `<button type="submit" class="button ${values[key] === choice ? "chosen" : ""}" value="${i}" ${busy()}>${esc(choice)}</button>`).join("")}</div>`
        : `<textarea name="${key}" aria-labelledby="diagnostic-question" maxlength="${key === "practice" ? 600 : 500}" required placeholder="Напиши своими словами">${esc(values[key])}</textarea>
        <div class="row"><button class="button primary"${busy()}>${key === "practice" ? "Завершить диагностику" : "Далее"} ${icon("next")}</button>
        ${key === "practice" ? '<button class="button" value="unknown" formnovalidate>Не знаю</button>' : ""}</div>`}
      ${step > 0 ? `<div>${button(icon("back") + "Назад", "diagnostic-back", "ghost", busy())}</div>` : ""}
      ${state.pending ? loadingStatus() : ""}
      ${state.failed ? `<p class="inline-error" role="alert">${esc(state.failed.message)}</p>` : ""}
    </form>
  </section></div>`;
}
function mentorText(text) {
  return /^(?:Добавил(?:а)? в черновик|Ответ сохран[её]н|Данные сохранены|Сохранил(?:а)? ответ)[.!]?$/iu.test(text.trim()) ? "" : text;
}
function assistantMessage(text, extra = "", styles = "") {
  return `<article class="message ${styles}">${brandMark}<div class="message-body">
    <span class="message-by">Наставник</span><div class="message-text">${tutorChat.markdown(text)}</div>
    <div class="message-meta">${extra}</div></div></article>`;
}
function messageExtras(item, allowRetry) {
  const links = item.message_id && item.sources?.length ? `<details><summary>Материалы по теме</summary>
    ${item.sources.map(src => `<a class="source-link" href="${esc(src.url)}" target="_blank" rel="noreferrer">${esc(src.title)}</a>`).join("")}</details>` : "";
  const prompt = item.prompt ? `<div class="conversation-question">${tutorChat.markdown(item.prompt)}</div>` : "";
  const notice = item.notice ? `<p class="small ${item.error ? "inline-error" : "muted"}">${esc(item.notice)}</p>` : "";
  const retry = allowRetry && item.retry ? `<div class="row">${button("Повторить запрос", "retry-guide", "", `data-turn="${esc(item.retry)}"${busy()}`)}</div>` : "";
  return prompt + notice + links + retry;
}
function renderMessage(item, allowRetry) {
  if (item.role === "user") return `${item.prompt ? assistantMessage(item.prompt) : ""}<article class="message user">
    <div class="message-body"><span class="message-by">Вы</span><p>${esc(item.text)}</p></div></article>`;
  const text = mentorText(item.text);
  const extra = messageExtras(item, allowRetry);
  return text || extra ? assistantMessage(text, extra, item.error && !text ? "error" : "help") : "";
}
function loadingStatus() {
  return `<p class="pending" role="status"><span class="spinner" aria-hidden="true"></span>${esc(state.pending.label)}</p>`;
}
function revisionButton(index, key, label = "Изменить") {
  return button(label, "edit-field", "text", `data-index="${index}" data-field="${esc(key)}"${busy()}`);
}
function instructionPreview() {
  const {project, index} = state;
  if (index !== 2 || !project.discussion || project.current !== 2 || !instructionText()) return "";
  const first = !project.messages.some(item => item.stage === 2 && item.role === "user");
  return `<details class="prompt instruction-preview" ${first ? "open" : ""}>
    <summary>Черновик системной инструкции</summary>
    <p class="small muted">Эти правила действуют при каждом запросе. Если хочешь что-то изменить, напиши об этом в чате.</p>
    <pre class="preview-text small">${esc(instructionText())}</pre>
    ${button("Копировать", "copy-draft", "text")}
  </details>`;
}
function reportBlock(step) {
  const result = step.review;
  if (!result) return "";
  const index = state.index;
  if (result.status === "accepted") {
    const descriptions = [
      "Ты определил, кому помогает ассистент и какую задачу он решает.",
      "Ты описал, что ассистент должен делать и где проходят его границы.",
      "Ты превратил требования в правила, которые можно передать модели.",
      "Ты определил, откуда помощник получает сведения и как ими пользуется.",
      "Ты составил запросы, по которым можно проверить поведение ассистента.",
    ];
    return `<section class="feedback success prompt">
      <h2 class="result-title">${icon("check")} Этап пройден</h2><p>${descriptions[index]}</p>
      <p class="muted">${esc(result.explanation.length <= 280 ? result.explanation : result.explanation.slice(0, 277).trimEnd() + "…")}</p>
      <div class="row"><button class="button primary" type="button" data-stage="${index + 1}"${busy()}>
      ${index + 1 === state.course.stages.length ? "Посмотреть итог" : "Следующий этап"} ${icon("next")}</button>
      ${button("Подробности в карточке", "open-drawer", "text")}</div></section>`;
  }
  const failed = result.origin === "model_error";
  if (state.project.discussion && state.project.next_action?.kind !== (failed ? "review" : "revise")) return "";
  if (state.project.discussion && result.criteria_results?.length) {
    const active = state.project.next_action?.question;
    if (active?.review_criterion) return `<section class="feedback prompt warn">
      <h2 class="result-title">Что осталось доработать</h2>
      ${active.prompt.split("\n").map(line => `<p>${esc(line)}</p>`).join("")}
    </section>`;
    const remaining = result.criteria_results.filter(item => item.status !== "met");
    return `<section class="feedback prompt warn">
      <h2 class="result-title">Что осталось доработать</h2>
      <p>${esc(result.explanation)}</p>
      ${remaining.slice(0, 1).map(item => `<p>${esc(item.why)}</p><p>${esc(item.action)}</p>`).join("")}
    </section>`;
  }
  const fields = stageFields(index);
  return `<section class="feedback prompt ${failed ? "failed" : "warn"}">
    <h2 class="result-title">${failed ? "Проверка недоступна" : "Нужно уточнить ответы"}</h2>
    <p>${esc(result.explanation)}</p>
    ${result.remarks?.length ? `<ul>${result.remarks.map(issue => {
      const field = fields.find(([key]) => key === issue.field);
      return `<li>${esc(issue.message)} ${field && !state.project.discussion ? revisionButton(index, field[0], "Исправить") : ""}</li>`;
    }).join("")}</ul>` : ""}
    ${state.project.discussion && !failed && result.next_action ? `<p>${esc(result.next_action)}</p>` : ""}
    ${failed ? `<div>${button("Повторить проверку", "review", "", busy())}</div>` : ""}
  </section>`;
}
function fieldSummary(value) {
  if (!Array.isArray(value)) return esc(value);
  return `<ul>${value.map(row => `<li>${Object.values(row).map(esc).join(" · ")}</li>`).join("")}</ul>`;
}
function guidanceBlock(step) {
  const index = state.index;
  const question = state.project.questions?.[index];
  const proposal = step.proposal;
  if (proposal) {
    const changes = proposal.changes ?? [{stage: index, field: proposal.field, value: proposal.value}];
    const heading = proposal.kind === "reuse" ? "Использовать уже согласованное решение?"
      : proposal.changes ? "Подтвердить изменение?" : "Ответ из предыдущего диалога";
    return `<section class="action-card prompt"><h2>${heading}</h2>
      <dl class="stage-summary">${changes.map(change => {
        const label = stageFields(change.stage).find(([key]) => key === change.field)?.[1];
        const previous = state.project.steps[change.stage].draft[change.field];
        const before = previous && (!Array.isArray(previous) || previous.length)
          ? `<dd><strong>Сейчас</strong> ${fieldSummary(previous)}</dd>` : "";
        return `<div><dt>${esc(label)}</dt>${before}<dd><strong>Предложение</strong> ${fieldSummary(change.value)}</dd></div>`;
      }).join("")}</dl>
      <div class="row">${button("Подтвердить", "confirm", "primary", busy())}
        ${button("Оставить как есть", "dismiss", "ghost", busy())}</div></section>`;
  }
  if (step.status === "accepted") return "";
  const ready = `<section class="action-card prompt"><h2>Проверь черновик</h2>
    <div class="row">${button("Проверить мой ответ", "review", "primary", busy())}
    ${button("Посмотреть черновик", "open-drawer", "text")}</div></section>`;
  if (state.project.discussion) {
    if (index !== state.project.current) return "";
    const action = state.project.next_action;
    if (!action || action.kind === "revise" || action.kind === "done") return "";
    if (action.kind === "review") return step.review?.origin === "model_error" ? "" : ready;
    const last = state.project.messages.findLast(item => item.stage === index && item.role === "tutor");
    if (last?.retry) return "";
    if (action.example) {
      return `<div class="prompt row">${button("Использовать этот пример", "adopt-example", "ghost", busy())}</div>`;
    }
    const prompt = action.question?.prompt;
    // A saved inline flag can refer to an older reply. Hide only a prompt
    // actually visible in this turn, including after help or a page reload.
    if (!prompt || last?.text.includes(prompt) || last?.prompt === prompt) return "";
    if (action.kind === "clarify") return assistantMessage(prompt);
    if (last?.kind === "opening" && index === 0) return "";
    return assistantMessage(prompt);
  }
  if (!question) {
    return ready;
  }
  const last = state.project.messages.findLast(item => item.stage === index && item.question_field);
  let prompt = last?.question_field === question.field && last?.prompt === question.prompt ? "" : assistantMessage(question.prompt);
  if (state.project.adaptive && index === 2 && question.field === "reasoning") {
    prompt += `<details class="prompt"><summary>Черновик системной инструкции</summary><pre class="preview-text">${esc(instructionText())}</pre></details>`;
  }
  if (question.kind === "collection") {
    return prompt + `<div class="row prompt">${revisionButton(index, question.field, "Заполнить задание")}</div>`;
  }
  const choices = [...new Set(question.choices.map(choice => choice.trim()).filter(Boolean))];
  if (choices.length < 2) return prompt;
  return prompt + `<div class="row prompt">${choices.map(choice =>
    `<button type="button" class="chip answer" data-action="quick-answer" data-value="${esc(choice)}"${busy()}>${esc(choice)}</button>`
  ).join("")}</div>`;
}

function tailMarkup() {
  const {project, index} = state;
  const messages = project.messages.filter(item => item.stage === index);
  const lastTurn = messages.findLast(item => item.turn);
  const pending = state.pending ? loadingStatus() : "";
  const retry = lastTurn?.role === "user" && !state.failed && lastTurn === messages.at(-1) ?
    assistantMessage("Наставник ещё не ответил.",
      button("Повторить запрос", "retry-guide", "", `data-turn="${esc(lastTurn.turn)}"${busy()}`), "error") : "";
  const failure = state.failed ? `<div class="prompt"><p class="inline-error" role="alert">${esc(state.failed.message)}</p>
      ${state.failed.retry ? `<div>${button("Повторить", "retry-network", "", busy())}</div>` : ""}</div>` : "";
  const step = project.steps[index];
  if (pending || retry || failure) return pending + retry + failure;
  return instructionPreview() + (step.proposal ? "" : reportBlock(step)) + guidanceBlock(step);
}
function renderThread() {
  const {project, index} = state;
  const messages = project.messages.filter(item => item.stage === index);
  const lastTurn = messages.findLast(item => item.turn);
  return `<div class="thread">
    <div class="chat-log">
      ${messages.map(item => renderMessage(item, item === lastTurn)).join("")}</div>
    <div class="chat-tail">${tailMarkup()}</div>
  </div>`;
}
function renderComposer() {
  return `<footer class="composer-wrap"><div class="composer-area"><form class="composer" data-form="guide" aria-label="Сообщение наставнику">
    <textarea name="message" rows="1" maxlength="2000" aria-label="Ваш ответ или вопрос" placeholder="Ваш ответ или вопрос…">${esc(state.messages.get(messageKey()))}</textarea>
    <button type="submit" class="button send primary" aria-label="Отправить" title="Отправить"${busy()}>${icon("send")}</button>
    <button type="button" class="button stop" data-action="stop-guide" aria-label="Остановить ответ" title="Остановить ответ" hidden>${icon("stop")}</button>
    </form><div class="row composer-tools" aria-label="Быстрые действия">
    ${button("Подсказка", "help", "ghost", 'data-intent="hint"' + busy())}
    ${button("Показать пример", "help", "ghost", 'data-intent="example"' + busy())}
    ${button("Объясни проще", "help", "ghost", 'data-intent="simple"' + busy())}
  </div></div></footer>`;
}
function renderFinal() {
  const {project} = state;
  const scope = fieldsFor(0);
  const version = project.versions.find(item => item.active);
  return `<div class="focus-wrap"><section class="completion">
    <div class="completion-top"><span class="success-mark">${icon("check")}</span><div>
      <h2>${esc(scope.name || project.name)}</h2><p>Ты прошёл все пять этапов и подготовил материалы для настройки.</p>
    </div></div>
    ${scope.purpose ? `<p>${esc(scope.purpose)}</p>` : ""}
    <h3>Системная инструкция</h3><pre class="preview-text">${esc(version?.text)}</pre>
    <div class="row">${button("Копировать инструкцию", "copy", "primary")}
      ${button("Экспорт проекта", "exports")}${button("Остальные материалы", "open-drawer", "ghost")}</div>
    <details class="details"><summary>Как настроить ассистента дальше</summary>
      <ol class="muted"><li>Перенесите системную инструкцию в настройки выбранной платформы.</li>
      <li>Подключите источники из плана и проверьте их актуальность.</li>
      <li>Прогоните сохранённые тесты и уточните инструкцию по результатам.</li></ol>
    </details>
  </section></div>`;
}
function renderProject({position = "latest", focus = null} = {}) {
  const {project, index} = state;
  const previousScroll = main.querySelector(".chat-scroll")?.scrollTop ?? 0;
  const previousFollow = state.viewport?.isFollowing() ?? false;
  state.viewport?.destroy();
  const staged = project.level && !state.finishDiagnosis && index < state.course.stages.length;
  main.innerHTML = `<div class="shell ${state.sidebar ? "" : "collapsed"}">${renderSidebar()}
    <section class="workspace">${workspaceHeader()}<div class="chat-region">
    <div class="chat-scroll" aria-label="${staged ? "Диалог и задания" : "Учебная область"}">
      ${!project.level || state.finishDiagnosis ? renderDiagnosis() : staged ? renderThread() : renderFinal()}
    </div>${staged ? '<button type="button" class="icon-button chat-jump" data-action="chat-bottom" aria-label="К последним сообщениям" title="К последним сообщениям" hidden>↓</button>' : ""}</div>
    ${staged ? renderComposer() : ""}</section></div>`;
  const scroll = main.querySelector(".chat-scroll");
  state.viewport = staged ? tutorChat.viewport(scroll, main.querySelector(".chat-jump"), position === "keep" ? previousFollow : true) : null;
  if (position === "latest" && staged) state.viewport.jumpToEnd();
  else if (position === "keep") scroll.scrollTop = previousScroll;
  state.viewport?.updateJump();
  if (focus) main.querySelector(focus)?.focus({preventScroll: true});
}

function syncSidebar() {
  const shell = main.querySelector(".shell");
  if (!shell) return;
  shell.classList.toggle("collapsed", !state.sidebar);
  shell.querySelector(".sidebar").hidden = !state.sidebar;
  shell.querySelector(".sidebar-scrim").hidden = !state.sidebar;
  state.viewport?.updateJump();
}

const drawerSections = ["Об ассистенте", "Возможности и ограничения", "Системная инструкция", "Знания и инструменты", "Проверка работы"];
function instructionText() {
  return stageAt(2).fields.filter(([key]) => fieldsFor(2)[key])
    .map(([key, label]) => label + "\n" + fieldsFor(2)[key]).join("\n\n");
}
function drawerSection(index) {
  const draft = fieldsFor(index);
  const labels = Object.fromEntries(stageFields(index).map(([key, label]) => [key, label]));
  const pick = keys => keys.filter(key => draft[key]?.length).map(key =>
    `<div><dt>${esc(labels[key])}</dt><dd>${fieldSummary(draft[key])}</dd></div>`).join("");
  const list = values => values.length ? `<ul>${values.map(value => `<li>${esc(value)}</li>`).join("")}</ul>` : "";
  let main = "";
  let shown = [];
  if (index === 0) { shown = ["name", "purpose", "audience"]; main = `<dl class="stage-summary">${pick(shown)}</dl>`; }
  if (index === 1) {
    shown = ["functions", "limits"];
    main = `${draft.functions?.length ? "<h4>Возможности</h4>" + list(draft.functions.map(row => row.text)) : ""}
      ${draft.limits ? "<h4>Ограничения</h4>" + list(draft.limits.split(/[;\n]+/).filter(Boolean)) : ""}`;
  }
  if (index === 1 && Object.keys(state.project.refinements ?? {}).length) {
    main += "<h4>Уточнения из системной инструкции</h4>" + list(Object.values(state.project.refinements).flatMap(text => text.split("\n")));
  }
  if (index === 2) {
    shown = stageAt(2).fields.map(([key]) => key);
    main = instructionText() ? `<pre class="preview-text small">${esc(instructionText())}</pre>${button("Копировать", "copy-draft", "text")}` : "";
    const versions = state.project.versions;
    if (versions.length) main += `<details class="details"><summary>История версий · ${versions.length}</summary>
      ${[...versions].reverse().map(v => `<details><summary>Версия ${v.number}${v.active ? " · действует" : ""}</summary>
        <pre class="preview-text small">${esc(v.text)}</pre></details>`).join("")}</details>`;
  }
  if (index === 3) {
    shown = ["strategy", "sources", "rules", "tools", ...(draft.strategy === "Не нужна" ? [] : ["update"])];
    main = `<dl class="stage-summary">${pick(shown)}</dl>`;
  }
  if (index === 4) {
    shown = ["cases"];
    main = draft.cases?.length ? `<ol class="drawer-tests">${draft.cases.map(row => `<li>
      <strong>${esc(row.query)}</strong><p class="small muted">${esc(row.kind)} · ${esc(row.conditions)}</p>
      <p>${esc(row.expected)}</p><p class="small muted">${esc(row.requirement)} · Признак успеха — ${esc(row.success)}</p></li>`).join("")}</ol>` : "";
  }
  const technical = pick(stageFields(index).map(([key]) => key).filter(key =>
    !shown.includes(key) && !(index === 3 && draft.strategy === "Не нужна" && key === "update")));
  return main + (technical ? `<details class="details"><summary>Подробная информация</summary>
    <dl class="stage-summary">${technical}</dl></details>` : "");
}
function renderDrawer(expand = []) {
  const {project} = state;
  const notes = project.steps.flatMap((step, index) => {
    const active = project.next_action;
    if (index === project.current && active?.kind === "revise" && active.question?.review_criterion) {
      return [{index, field: active.question.field, message: active.question.prompt}];
    }
    return (step.review?.remarks ?? []).map(note => ({...note, index}));
  });
  const chosen = new Set(expand);
  drawer.innerHTML = `<div class="drawer-heading spread"><h2 id="drawer-title">Мой ассистент</h2>
    ${iconButton("close", "close-drawer", "Закрыть карточку")}</div><div class="drawer-body">
    ${project.steps.map((step, index) => `<details class="details" data-details="${index}" ${chosen.has(String(index)) ? "open" : ""}>
      <summary>${drawerSections[index]}</summary>
      ${step.status === "stale" ? '<p class="small muted">Понадобится повторная проверка.</p>' : ""}
      ${step.status === "stale" && project.discussion ? "" : Object.values(step.draft).some(value => value?.length)
        ? drawerSection(index) : '<p class="small muted">Будет заполнено на следующем этапе.</p>'}
      ${index <= project.current ? button("Редактировать раздел", "edit-section", "text", `data-index="${index}"`) : ""}</details>`).join("")}
    ${notes.length ? `<details class="details" data-details="notes" ${chosen.has("notes") ? "open" : ""}><summary>Замечания · ${notes.length}</summary>
      <ul>${notes.map(note => `<li class="small">${esc(note.message)}
      ${note.index <= project.current && stageFields(note.index).some(([key]) => key === note.field) ?
        revisionButton(note.index, note.field, "Исправить") : ""}</li>`).join("")}</ul></details>` : ""}
    <div class="details">${button(project.completed ? "Экспорт проекта" : "Экспорт черновика", "exports", "text")}</div></div>`;
}
function showDrawer(index) {
  renderDrawer(index === undefined ? [] : [String(index)]);
  if (!drawer.open) drawer.showModal();
}
function refreshDrawer() {
  if (!drawer.open) return;
  const open = [...drawer.querySelectorAll("details[data-details][open]")].map(item => item.dataset.details);
  const active = drawer.contains(document.activeElement) ? document.activeElement : null;
  const section = active?.closest("details[data-details]")?.dataset.details;
  const top = drawer.scrollTop;
  renderDrawer(open);
  drawer.scrollTop = top;
  if (active) {
    const target = section ? drawer.querySelector(`details[data-details="${section}"] > summary`) :
      drawer.querySelector('[data-action="close-drawer"]');
    target?.focus({preventScroll: true});
  }
}
function showModal(markup) {
  modal.innerHTML = markup;
  if (!modal.open) modal.showModal();
}
function showNewProject() {
  showModal(`<h2 id="modal-title">Новый проект</h2><p class="muted">Дайте проекту рабочее название.</p>
    <form data-form="new">
      <label>Название проекта<input name="name" required maxlength="100" placeholder="Например, помощник интернет-магазина" autofocus></label>
      <p class="inline-error" role="alert" hidden></p><div class="row">
        <button class="button primary" type="submit">Создать проект</button>
        ${button("Отмена", "close-modal", "ghost")}
      </div></form>`);
}
function settings() {
  const mode = state.course.model;
  const description = mode.mode === "demo" ? "API модели не настроен. В деморежиме диалог ведут локальные правила. Чтобы модель могла задавать вопросы по контексту, настрой её в .env."
    : mode.mode === "api" ? "Настроенная модель · " + mode.model
    : "Проверьте адрес, ключ и название модели в настройках приложения.";
  showModal(`<h2 id="modal-title">Настройки</h2><p>${esc(description)}</p>
    <p class="small muted">Для подключения модели задайте параметры в файле .env и перезапустите приложение. Порядок настройки описан в README.</p>
    ${button("Закрыть", "close-modal")}`);
}
function exportsDialog() {
  const base = `/api/projects/${state.project.id}/export/`;
  showModal(`<h2 id="modal-title">Экспорт ${state.project.completed ? "проекта" : "черновика"}</h2>
    <p class="small muted">Markdown удобно читать, JSON можно открыть в другом приложении.</p><div class="row">
    <a class="button primary" href="${base}md" download>Скачать Markdown</a>
    <a class="button" href="${base}json" download>Скачать JSON</a>${button("Закрыть", "close-modal", "ghost")}</div>`);
}
function startEditor(index, field, proposedValue) {
  if (index > state.project.current) return;
  const descriptor = stageFields(index).find(([key]) => key === field);
  if (!descriptor) return;
  const [, label, options] = descriptor;
  const value = proposedValue ?? fieldsFor(index)[field];
  state.editor = {index, field, label, options, value, rows: isRows(options) ? (value ?? []).map(row => ({...row})) : null, row: null, part: 0};
  renderEditor();
}
function renderEditor() {
  const e = state.editor;
  const error = '<p class="inline-error" role="alert" hidden></p>';
  if (!e.rows) {
    showModal(`<h2 id="modal-title">${esc(e.label)}</h2><form data-form="edit">
      <label>Ваш ответ${e.options ? `<select name="value" autofocus>${selectOptions(e.options, e.value)}</select>`
        : `<textarea name="value" maxlength="4000" autofocus>${esc(e.value)}</textarea>`}</label>${error}
      <div class="row"><button type="submit" class="button primary">Сохранить</button>${button("Отмена", "close-modal", "ghost")}</div></form>`);
    return;
  }
  if (e.row === null) {
    showModal(`<h2 id="modal-title">${esc(e.label)}</h2><form data-form="edit-list"><div class="collection-list">
      ${e.rows.map((row, index) => `<div class="spread"><p class="small wrap">${esc(row.text || row.query || `Запись ${index + 1}`)}</p>
        <div class="row">${button("Изменить", "edit-row", "ghost", `data-row="${index}"`)}
        ${button("Удалить", "remove-row", "ghost danger", `data-row="${index}"`)}</div></div>`).join("")
        || '<p class="small muted">Записей пока нет.</p>'}
      <div>${button(e.field === "cases" ? "Добавить тест" : "Добавить функцию", "edit-row", "", e.rows.length >= 25 ? "disabled" : "")}</div>
      </div>${error}<div class="row"><button type="submit" class="button primary">Сохранить список</button>
      ${button("Отмена", "close-modal", "ghost")}</div></form>`);
    return;
  }
  const portion = e.options.slice(e.part, e.part + 2);
  const hasNext = e.part + 2 < e.options.length;
  showModal(`<h2 id="modal-title">${e.field === "cases" ? "Тестовый случай" : "Функция ассистента"}</h2>
    ${e.options.length > 2 ? `<p class="small muted">Часть ${e.part / 2 + 1} из ${Math.ceil(e.options.length / 2)}</p>` : ""}
    <form data-form="row">${portion.map(([key, label]) => {
      const choices = key === "kind" ? state.course.kinds : key === "requirement" ? fieldsFor(1).functions?.map(row => row.code) : null;
      return `<label>${esc(label)}${choices
        ? `<select name="${key}" required>${selectOptions(choices, e.row[key])}</select>`
        : `<textarea name="${key}" maxlength="4000" required>${esc(e.row[key])}</textarea>`}</label>`;
    }).join("")}<div class="row">
      <button class="button primary" type="submit">${hasNext ? "Далее" : "Готово"}</button>
      ${button(e.part ? "Назад" : "Отмена", "row-back", "ghost")}</div>
    </form>`);
  modal.querySelector("textarea, select")?.focus();
}
function startRow(index) {
  const editor = state.editor;
  editor.rowIndex = index ?? editor.rows.length;
  editor.row = {...editor.rows[editor.rowIndex]};
  editor.part = 0;
  renderEditor();
}
function advanceRow(form) {
  const editor = state.editor;
  Object.assign(editor.row, Object.fromEntries(new FormData(form)));
  if (editor.part + 2 < editor.options.length) editor.part += 2;
  else {
    editor.rows[editor.rowIndex] = editor.row;
    editor.row = null;
  }
  renderEditor();
}
function editError(message) {
  const element = modal.querySelector(".inline-error");
  if (element) {
    element.hidden = false;
    element.textContent = message;
  } else notify(message);
}

async function navigate() {
  const generation = ++state.generation;
  if (state.stream) {
    stopGuide();
    state.stream.controller.abort();
    state.stream = null;
    state.busy = false;
  }
  state.failed = null;
  state.pending = null;
  state.finishDiagnosis = false;
  if (modal.open) modal.close();
  if (drawer.open) drawer.close();
  const hash = location.hash.slice(1);
  try {
    const id = /^project\/([a-f0-9]{32})$/.exec(hash)?.[1];
    if (id) {
      let project = await api("/api/projects/" + id);
      if (!project.completed && (!project.adaptive || (!project.discussion && state.course.model.mode === "api"))) {
        try {
          project = await api("/api/projects/" + id + "/adapt", {
            revision: project.revision, operation: crypto.randomUUID(), discussion: true,
          });
        } catch (error) {
          if (error.status !== 404) throw error;
          notify("Сервер использует прежний маршрут. Перезапусти приложение.");
        }
      }
      if (generation !== state.generation) return;
      state.route = "project";
      state.project = project;
      state.index = project.current;
      renderProject();
    } else {
      const library = hash === "library";
      const items = await api(library ? "/api/knowledge" : "/api/projects");
      if (generation !== state.generation) return;
      state.route = library ? "library" : "home";
      state.project = null;
      state.catalog = items;
      renderCatalog();
    }
  } catch (error) {
    if (generation === state.generation) {
      main.innerHTML = `${siteHeader()}<div class="home"><p class="inline-error" role="alert">${esc(error.message)}</p>
        ${button("Повторить", "reload", "text")}</div>`;
    }
  }
}
function setStage(index) {
  if (!state.project.level || index > state.project.current) return;
  state.index = index;
  state.finishDiagnosis = false;
  state.failed = null;
  if (matchMedia("(max-width: 850px)").matches) state.sidebar = false;
  renderProject({focus: ".workspace-header h1"});
}
async function newProject(form) {
  const submit = form.querySelector("[type=submit]");
  if (submit.disabled) return;
  const name = form.elements.name.value.trim();
  if (!name) { editError("Введите название проекта."); return; }
  submit.disabled = true;
  try {
    const project = await api("/api/projects", {name, adaptive: true, discussion: true});
    if (modal.contains(form) && modal.open) {
      modal.close();
      location.hash = "project/" + project.id;
    }
  } catch (error) {
    if (modal.contains(form) && modal.open) editError(error.message);
  } finally {
    submit.disabled = false;
  }
}
function request(action, data = {}, options = {}) {
  const stage = options.index ?? state.index;
  const projectId = state.project.id;
  const payload = {stage, revision: state.project.revision, operation: crypto.randomUUID(), ...data};
  const operation = {action, payload, projectId, label: options.label, editor: options.editor, draftText: options.draftText};
  return action === "guide" ? performGuide(operation) : perform(operation);
}
function updateComposer() {
  const send = main.querySelector(".composer .send");
  const stop = main.querySelector(".composer .stop");
  if (!send || !stop) return;
  const controlling = state.stream && !state.stream.buffered;
  send.hidden = !!controlling;
  send.disabled = state.busy;
  stop.hidden = !controlling;
  stop.disabled = !!state.stream?.stopping;
  main.querySelectorAll(".composer-tools button").forEach(control => { control.disabled = state.busy; });
}
function stopGuide() {
  const stream = state.stream;
  if (!stream || stream.stopping || stream.buffered) return;
  stream.stopping = true;
  const indicator = stream.node.querySelector(".pending");
  if (indicator) indicator.lastChild.textContent = "Останавливаем ответ…";
  updateComposer();
  if (stream.started) tellServerToStop(stream);
}
function tellServerToStop(stream) {
  api(`/api/projects/${stream.operation.projectId}/guide-stop`, {
    operation: stream.operation.payload.operation,
  }).catch(() => {
    if (state.stream === stream) {
      stream.stopping = false;
      updateComposer();
      notify("Не удалось остановить запрос. Попробуй ещё раз.");
    }
  });
}
function replaceStreamText(stream, text) {
  if (state.stream !== stream || !stream.node.isConnected || stream.painted === text) return;
  stream.node.querySelector(".message-text").innerHTML = tutorChat.markdown(text);
  stream.node.querySelector(".message-meta").replaceChildren();
  stream.painted = text;
  state.viewport?.contentChanged();
}
async function performGuide(operation) {
  if (state.busy || state.project?.id !== operation.projectId) return;
  const log = main.querySelector(".chat-log");
  const tail = main.querySelector(".chat-tail");
  if (!log || !tail) return;
  const previous = state.project;
  const {projectId, payload, draftText} = operation;
  state.busy = true;
  state.failed = null;
  tail.replaceChildren();
  state.pending = {label: "Наставник отвечает…"};
  log.insertAdjacentHTML("beforeend", assistantMessage("", loadingStatus(), "incoming"));
  state.pending = null;
  const stream = {operation, node: log.lastElementChild, controller: new AbortController(), text: "", painted: ""};
  state.stream = stream;
  const active = () => state.stream === stream && stream.node.isConnected;
  state.viewport?.contentChanged();
  updateComposer();
  try {
    const response = await fetch(`/api/projects/${projectId}/guide-stream`, {
      method: "POST", headers: {"Content-Type": "application/json", Accept: "text/event-stream"},
      body: JSON.stringify(payload), signal: stream.controller.signal,
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new RequestError(body.error ?? "Не удалось начать ответ.", response.status);
    }
    const updated = await tutorChat.events(response, (event, data) => {
      if (!active()) return;
      if (event === "started") {
        stream.started = true;
        stream.turn = data.user.turn;
        if (!data.retry) {
          stream.node.insertAdjacentHTML("beforebegin", renderMessage(data.user, false));
          if (draftText && state.messages.get(messageKey()) === draftText) {
            state.messages.delete(messageKey());
            main.querySelector(".composer textarea").value = "";
          }
        }
        if (data.retry) {
          const retryButtons = log.querySelectorAll('[data-action="retry-guide"]');
          const failedReply = [...retryButtons].find(control => control.dataset.turn === data.user.turn);
          if (failedReply === document.activeElement) main.querySelector(".composer textarea")?.focus({preventScroll: true});
          failedReply?.closest("article")?.remove();
        }
        if (stream.stopping) tellServerToStop(stream);
        state.viewport?.startTurn(data.retry ? stream.node : stream.node.previousElementSibling);
      } else if (event === "delta") {
        if (stream.stopping) return;
        stream.text += data.text;
        if (!stream.frame) stream.frame = requestAnimationFrame(() => {
          stream.frame = null;
          replaceStreamText(stream, stream.text);
        });
      } else if (event === "buffered") {
        stream.buffered = true;
        updateComposer();
        return tutorChat.reveal(mentorText(data.text), text => replaceStreamText(stream, text), active);
      }
    });
    if (!active()) return;
    state.project = updated;
    if (stream.frame) cancelAnimationFrame(stream.frame);
    const reply = updated.messages.at(-1);
    if (stream.started && reply?.role === "tutor" && reply.turn === stream.turn) {
      const text = mentorText(reply.text);
      const extra = messageExtras(reply, true);
      if (text || extra) {
        replaceStreamText(stream, text);
        stream.node.classList.remove("incoming");
        stream.node.classList.toggle("error", !!reply.error && !text);
        stream.node.querySelector(".message-meta").innerHTML = extra;
      } else stream.node.remove();
    } else {
      stream.node.remove();
      const known = previous.messages.length;
      updated.messages.slice(known).filter(item => item.stage === state.index).forEach(item => {
        log.insertAdjacentHTML("beforeend", renderMessage(item, true));
      });
    }
    refreshDrawer();
  } catch (error) {
    if (!active()) return;
    if (stream.frame) cancelAnimationFrame(stream.frame);
    if (stream.painted) {
      stream.node.querySelector(".message-meta").replaceChildren();
      stream.node.classList.remove("incoming");
    } else stream.node.remove();
    if (error.status === 409) {
      try {
        const project = await api("/api/projects/" + projectId);
        if (state.stream !== stream) return;
        state.project = project;
        state.index = Math.min(state.index, project.current);
      } catch { /* Оставляем введённый текст в поле ввода. */ }
    }
    const retry = !error.status || error.status >= 500 ? operation : null;
    const message = error instanceof TypeError ? "Связь с приложением прервалась. Можно повторить запрос." : error.message;
    state.failed = {message, retry};
  } finally {
    if (state.stream === stream) {
      state.busy = false;
      state.stream = null;
      if (state.failed && state.project !== previous) renderProject({position: "keep"});
      else {
        const retries = [...log.querySelectorAll('[data-action="retry-guide"]')];
        retries.forEach((control, index) => {
          control.disabled = index !== retries.length - 1 || control.dataset.turn !== state.project.messages.at(-1)?.retry;
        });
        tail.innerHTML = tailMarkup();
        state.viewport?.contentChanged();
      }
      updateComposer();
      if (drawer.open) refreshDrawer();
    }
  }
}
async function perform(operation) {
  if (state.busy || state.project?.id !== operation.projectId) return;
  const {action, payload, projectId, label, editor, draftText} = operation;
  const originalIndex = state.index;
  const generation = state.generation;
  const controls = editor ? [...modal.querySelectorAll("button:not(:disabled), textarea:not(:disabled), select:not(:disabled)")] : [];
  state.busy = true;
  state.failed = null;
  state.pending = label ? {label} : null;
  controls.forEach(el => { el.disabled = true; });
  if (editor) modal.setAttribute("aria-busy", "true");
  renderProject({position: "keep"});
  const currentRoute = () => state.generation === generation && state.project?.id === projectId;
  let focus;
  try {
    const project = await api(`/api/projects/${projectId}/${action}`, payload);
    if (!currentRoute()) return;
    state.project = project;
    if (draftText && state.messages.get(`${projectId}/${payload.stage}`) === draftText) {
      state.messages.delete(`${projectId}/${payload.stage}`);
    }
    if (action === "diagnostic") {
      state.finishDiagnosis = true;
      state.diagnoses.delete(projectId);
    }
    if (editor || action === "confirm") state.index = Math.min(state.index, project.current);
    if (editor) {
      modal.close();
      notify("Изменения сохранены.");
    }
    focus = ["confirm", "dismiss"].includes(action) ? ".composer textarea" : null;
  } catch (error) {
    if (!currentRoute()) return;
    if (error.status === 409) {
      try {
        const refreshed = await api("/api/projects/" + projectId);
        if (!currentRoute()) return;
        state.project = refreshed;
        state.index = Math.min(state.index, refreshed.current);
      } catch { /* Сохраняем введённый текст при отсутствии связи. */ }
    }
    if (editor && modal.open) editError(error.message);
    else {
      state.failed = {message: error.message, retry: !error.status || error.status >= 500 ? operation : null};
      focus = action === "guide" ? ".composer textarea" : null;
    }
  } finally {
    state.busy = false;
    controls.forEach(el => { el.disabled = false; });
    modal.removeAttribute("aria-busy");
    if (state.route === "project" && state.project) {
      state.pending = null;
      if (currentRoute() && drawer.open) refreshDrawer();
      renderProject({position: currentRoute() && state.index !== originalIndex ? "latest" : "keep",
        focus: currentRoute() && !drawer.open && !modal.open ? focus : null});
    }
  }
}
function answerDiagnostic(form, submitter) {
  const steps = diagnosticSteps();
  const entry = diagnosis();
  const step = steps[entry.step];
  const value = step.options ? step.options[Number(submitter?.value)] :
    submitter?.value === "unknown" ? "Не знаю" : form.elements[step.key].value.trim();
  if (!value) return;
  entry.values[step.key] = value;
  if (entry.step < steps.length - 1) {
    entry.step += 1;
    renderProject({focus: "#diagnostic-question"});
    return;
  }
  const {values} = entry;
  const answers = Object.fromEntries(steps.filter(item => item.options).map(({key}) => [key, values[key]]));
  request("diagnostic", {answers, practice: values.practice}, {label: "Подбираем уровень…"});
}

document.addEventListener("submit", event => {
  const form = event.target.closest("[data-form]");
  if (!form) return;
  event.preventDefault();
  const type = form.dataset.form;
  if (type === "new") { newProject(form); return; }
  if (state.busy) return;
  if (type === "diagnostic") { answerDiagnostic(form, event.submitter); return; }
  if (type === "guide") {
    const value = form.elements.message.value;
    if (!value.trim()) { form.elements.message.focus(); return; }
    state.messages.set(messageKey(), value);
    form.elements.message.focus({preventScroll: true});
    request("guide", {message: value}, {label: "Наставник отвечает…", draftText: value});
    return;
  }
  if (type === "row") { advanceRow(form); return; }
  if (type === "edit" || type === "edit-list") {
    const {index, field, rows} = state.editor;
    request("edit", {field, value: rows ?? form.elements.value.value}, {index, editor: true});
  }
});
document.addEventListener("input", event => {
  const input = event.target;
  if (input.matches('.composer textarea')) state.messages.set(messageKey(), input.value);
  if (input.matches('[data-form="diagnostic"] textarea')) diagnosis().values[input.name] = input.value;
});
document.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.target.matches(".composer textarea")) {
    event.preventDefault();
    event.target.form.requestSubmit();
  }
});
document.addEventListener("click", async event => {
  const control = event.target.closest("button[data-action], button[data-stage]");
  if (!control) return;
  const {action} = control.dataset;
  if (action === "toggle-sidebar") {
    state.sidebar = !state.sidebar;
    syncSidebar();
    main.querySelector(state.sidebar ? '.sidebar [data-action="toggle-sidebar"]' : ".nav-open")?.focus({preventScroll: true});
    return;
  }
  if (action === "chat-bottom") { state.viewport?.jumpToEnd(); return; }
  if (action === "stop-guide") { stopGuide(); return; }
  if (action === "open-drawer") { showDrawer(); return; }
  if (action === "close-drawer") { drawer.close(); return; }
  if (action === "close-modal") { modal.close(); return; }
  if (action === "reload") { navigate(); return; }
  if (state.busy) return;
  if (control.dataset.stage !== undefined) { setStage(Number(control.dataset.stage)); return; }
  switch (action) {
    case "new": showNewProject(); break;
    case "delete-project": {
      const project = state.catalog.find(item => item.id === control.dataset.id);
      if (!project || !window.confirm(`Удалить проект «${project.name}» и все его данные? Восстановить его не получится.`)) break;
      control.disabled = true;
      api(`/api/projects/${project.id}/delete`, {confirm: true})
        .then(() => { notify("Проект удалён."); if (state.route === "home") return navigate(); })
        .catch(error => { control.disabled = false; notify(error.message); });
      break;
    }
    case "settings": settings(); break;
    case "exports": exportsDialog(); break;
    case "final": setStage(state.course.stages.length); break;
    case "start-route": setStage(0); break;
    case "diagnostic-back":
      diagnosis().step -= 1;
      state.failed = null;
      renderProject({focus: "#diagnostic-question"});
      break;
    case "quick-answer": request("guide", {message: control.dataset.value}, {label: "Наставник отвечает…"}); break;
    case "adopt-example": request("guide", {message: "Используй этот пример"}, {label: "Сохраняем пример…"}); break;
    case "help": request("guide", {intent: control.dataset.intent}, {label: "Наставник отвечает…"}); break;
    case "retry-guide": request("guide", {retry: control.dataset.turn}, {label: "Наставник отвечает…"}); break;
    case "retry-network": {
      const retry = state.failed?.retry;
      if (retry) retry.action === "guide" ? performGuide(retry) : perform(retry);
      break;
    }
    case "confirm":
    case "dismiss":
      request(action, {proposal: state.project.steps[state.index].proposal.id});
      break;
    case "edit-section": {
      const index = Number(control.dataset.index);
      showModal(`<h2 id="modal-title">${drawerSections[index]}</h2><div class="collection-list">
        ${stageFields(index).map(([key, label]) => revisionButton(index, key, esc(label))).join("")}</div>`);
      break;
    }
    case "edit-field": startEditor(Number(control.dataset.index), control.dataset.field); break;
    case "review": request("review", {}, {label: "Проверяем задание…"}); break;
    case "edit-row": startRow(control.dataset.row === undefined ? undefined : Number(control.dataset.row)); break;
    case "remove-row": state.editor.rows.splice(Number(control.dataset.row), 1); renderEditor(); break;
    case "row-back":
      Object.assign(state.editor.row, Object.fromEntries(new FormData(modal.querySelector("form"))));
      if (state.editor.part) state.editor.part -= 2;
      else state.editor.row = null;
      renderEditor();
      break;
    case "copy":
    case "copy-draft": {
      const text = action === "copy-draft" ? instructionText() : state.project.versions.find(item => item.active)?.text ?? "";
      try { await navigator.clipboard.writeText(text); notify("Системная инструкция скопирована."); }
      catch {
        showModal(`<h2 id="modal-title">Системная инструкция</h2>
          <label>Текст для копирования<textarea readonly>${esc(text)}</textarea></label>${button("Закрыть", "close-modal")}`);
        modal.querySelector("textarea").select();
      }
      break;
    }
  }
});
modal.addEventListener("cancel", event => { if (modal.hasAttribute("aria-busy")) event.preventDefault(); });
drawer.addEventListener("click", event => {
  if (event.target === drawer) {
    const rect = drawer.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right) drawer.close();
  }
});
matchMedia("(max-width: 850px)").addEventListener("change", event => {
  state.sidebar = !event.matches;
  if (state.project) syncSidebar();
});
window.addEventListener("hashchange", navigate);

(async () => {
  try {
    if (typeof tutorChat === "undefined") {
      throw new Error("Перезапусти сервер «Практикума ИИ» и обнови страницу, чтобы открыть новый чат.");
    }
    state.course = await api("/api/course");
    await navigate();
  } catch (error) {
    main.innerHTML = `${siteHeader()}<section class="home"><p class="inline-error" role="alert">${esc(error.message)}</p></section>`;
  }
})();
