const assert = require("node:assert/strict");
const test = require("node:test");
const vm = require("node:vm");
const fs = require("node:fs");
const path = require("node:path");

const script = name => fs.readFileSync(path.join(__dirname, "../app/static", name), "utf8");
const app = new vm.Script([
  script("conversation.js"), script("app.js").split('document.addEventListener("submit"')[0],
  "Object.assign(state, {index: 2, project, course}); tailMarkup()"
].join("\n"));

function render(next_action, review = null, messages = []) {
  const step = {draft: {format: "40–60 секунд <script>"}, status: "draft", review};
  return app.runInNewContext({
    document: {querySelector: () => ({})}, matchMedia: () => ({matches: false}),
    project: {current: 2, discussion: true, steps: [{}, {}, step], messages, next_action},
    course: {stages: [{}, {}, {fields: [["format", "Формат"]]}]},
  });
}

test("a complete draft offers one review and escapes the rendered instruction", () => {
  const html = render({kind: "review"});
  assert.equal(html.match(/data-action="review"/g).length, 1);
  assert.match(html, /40–60 секунд &lt;script&gt;/);
  assert.doesNotMatch(html, /adopt-example|<script>/);
});

test("a failed check leaves only the retry action for review", () => {
  const html = render({kind: "review"}, {origin: "model_error", status: "insufficient", explanation: "Сбой"});
  assert.equal(html.match(/data-action="review"/g).length, 1);
  assert.match(html, /Повторить проверку/);
  assert.doesNotMatch(html, /Проверить мой ответ/);
});

test("a worked example can be used without repeating the exercise", () => {
  const question = {field: "reasoning", prompt: "Как это работает?"};
  const action = {kind: "ask", question};
  const history = [{role: "tutor", stage: 2, text: question.prompt}];
  assert.match(render(action), /Как это работает/);
  assert.doesNotMatch(render(action, null, history), /Как это работает/);
  const html = render({...action, example: "Один ответ"});
  assert.match(html, /data-action="adopt-example"/);
  assert.doesNotMatch(html, /Как это работает|data-action="review"/);
});

test("a stale inline marker cannot hide the task after a hint", () => {
  const question = {field: "reasoning", prompt: "Как это работает?", inline: true};
  const action = {kind: "ask", question};
  const last = {role: "tutor", stage: 2, discussion_turn: true, text: "Возьми знакомый пример."};
  assert.match(render(action, null, [last]), /Как это работает/);
  assert.doesNotMatch(render(action, null, [{...last, text: question.prompt}]), /Как это работает/);
});

test("a paused animation cannot keep the response stream waiting", async () => {
  let timeout, frame, onVisibility;
  const chat = vm.runInNewContext(script("conversation.js") + "\ntutorChat;", {
    document: {
      hidden: false,
      addEventListener(event, callback) { onVisibility = callback; },
      removeEventListener(event, callback) { if (callback === onVisibility) onVisibility = null; },
    },
    matchMedia: () => ({matches: false}),
    requestAnimationFrame: callback => { frame = callback; return 42; },
    cancelAnimationFrame: () => {},
    setTimeout: callback => { timeout = callback; return 15; },
    clearTimeout: () => {},
  });
  const result = [];
  const first = chat.reveal("Первый ответ", text => result.push(text), () => true);
  timeout();
  await first;
  frame(9999);
  assert.equal(onVisibility, null);
  const second = chat.reveal("Второй ответ", text => result.push(text), () => true);
  onVisibility();
  await second;
  timeout();
  const stopped = chat.reveal("Отмена", text => result.push(text), () => false);
  timeout();
  await stopped;
  assert.deepEqual(result, ["Первый ответ", "Второй ответ"]);
});

test("the review card uses the same escaped task as the next reply", () => {
  const question = {field:"format", review_criterion:"meaning", prompt:"Длина < 60 секунд.\nПодходит этот вариант?"};
  const review = {origin:"api", status:"insufficient", criteria_results:[
    {status:"missing", why:"Старая цель", action:"Ответь подробнее."}
  ]};
  const html = render({kind:"revise",question},review);
  assert.match(html,/Длина &lt; 60 секунд/);
  assert.equal(html.match(/Подходит этот вариант/g).length,1);
  assert.doesNotMatch(html,/Старая цель|Ответь подробнее|data-action="review"/);
});
