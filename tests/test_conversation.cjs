const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {test} = require("node:test");

const source = fs.readFileSync(path.join(__dirname, "../app/static/conversation.js"), "utf8");
const chat = vm.runInNewContext(source + "\ntutorChat;", {TextDecoder});

test("Markdown retains structure and escapes executable markup", () => {
  const markdown = [
    "## План", "", "2. Проверить **вариант**", "   - Один элемент",
    "3. Сверить `код`", "", "```javascript", "<script>bad()</script>", "```", "",
    "[Сайт](https://example.org) [лишнее](javascript:bad)",
  ].join("\n");
  const html = chat.markdown(markdown);
  assert.match(html, /<h4>План<\/h4>/);
  assert.match(html, /<ol start="2"><li>Проверить <strong>вариант<\/strong><ul>/);
  assert.match(html, /<pre><code>&lt;script&gt;/);
  assert.match(html, /href="https:\/\/example.org"/);
  assert.doesNotMatch(html, /<script|href="javascript/);
});

test("SSE parses split frames including UTF-8 characters", async () => {
  const input = new TextEncoder().encode(
    'event: started\r\ndata: {"user":{}}\r\n\r\n' +
    'event: delta\ndata: {"text":"Текст"}\n\n' +
    'event: done\ndata: {"current":0}\n\n',
  );
  const stream = new ReadableStream({
    start(controller) {
      for (let index = 0; index < input.length; index += 3) {
        controller.enqueue(input.slice(index, index + 3));
      }
      controller.close();
    },
  });
  const received = [];
  const project = await chat.events(new Response(stream), (event, data) => { received.push([event, data]); });
  assert.equal(received[1][1].text, "Текст");
  assert.equal(project.current, 0);
});

test("scroll stops at the start of a long turn and respects manual reading", () => {
  let position = 200;
  let scrollListener;
  const scroll = {
    clientHeight: 300, scrollHeight: 500,
    get scrollTop() { return position; },
    set scrollTop(value) { position = Math.max(0, Math.min(this.scrollHeight - this.clientHeight, value)); },
    addEventListener(_, fn) { scrollListener = fn; },
    getBoundingClientRect() { return {top: 0}; },
  };
  const jump = {hidden: true};
  const viewport = chat.viewport(scroll, jump);
  const request = {getBoundingClientRect: () => ({top: 420 - position})};
  scroll.scrollHeight = 570;
  viewport.startTurn(request);
  scrollListener();
  assert.equal(position, 270);
  assert.equal(jump.hidden, true);
  scroll.scrollHeight = 1300;
  viewport.contentChanged();
  scrollListener();
  assert.equal(position, 406);
  assert.equal(jump.hidden, false);
  assert.equal(viewport.isFollowing(), false);
  scroll.scrollTop = 120;
  scrollListener();
  scroll.scrollHeight = 1500;
  viewport.contentChanged();
  assert.equal(position, 120);
  viewport.jumpToEnd();
  scrollListener();
  assert.equal(position, 1200);
  assert.equal(jump.hidden, true);
  scroll.scrollHeight = 1600;
  viewport.contentChanged();
  assert.equal(position, 1300);
});

test("following resumes when a reader manually returns to the bottom", () => {
  let onScroll;
  const scroll = {scrollHeight: 900, clientHeight: 300, scrollTop: 600,
    addEventListener: (_, fn) => { onScroll = fn; }};
  const button = {hidden: true};
  const viewport = chat.viewport(scroll, button);
  scroll.scrollTop = 340;
  onScroll();
  scroll.scrollHeight = 950;
  viewport.contentChanged();
  assert.equal(scroll.scrollTop, 340);
  scroll.scrollTop = 650;
  onScroll();
  scroll.scrollHeight = 1000;
  viewport.contentChanged();
  assert.equal(scroll.scrollTop, 700);
  assert.equal(button.hidden, true);
});

test("mentor questions have no duplicate text input or empty option row", () => {
  const app = fs.readFileSync(path.join(__dirname, "../app/static/app.js"), "utf8").split("\n(async () => {")[0];
  const {state, guidanceBlock, renderMessage} = vm.runInNewContext(
    app + "\n({state, guidanceBlock, renderMessage});",
    {document: {querySelector: () => ({addEventListener() {}}), addEventListener() {}}, window: {addEventListener() {}},
      matchMedia: () => ({addEventListener() {}}), tutorChat: chat},
  );

  for (let stage = 0; stage < 5; stage += 1) {
    const question = {field: "question", prompt: "Обычный вопрос?", kind: "text", choices: []};
    state.index = stage;
    state.project = {questions: Array.from({length: 5}, () => question), messages: []};
    const markup = guidanceBlock({});
    assert.match(markup, /<p>Обычный вопрос\?<\/p>/);
    assert.doesNotMatch(markup, /<h2|<button|class="row/);

    state.project.messages = [{stage, question_field: "question", prompt: question.prompt}];
    question.choices = ["Один вариант", "", "Один вариант"];
    assert.equal(guidanceBlock({}), "");
    question.choices = ["Покупатели", "Сотрудники"];
    assert.equal((guidanceBlock({}).match(/data-action="quick-answer"/g) ?? []).length, 2);
    assert.equal(renderMessage({role: "guide", text: "Добавил в черновик."}), "");
  }
});
