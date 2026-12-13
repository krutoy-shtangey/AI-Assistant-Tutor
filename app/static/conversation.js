"use strict";

const tutorChat = (() => {
  const html = value => String(value).replace(/[&<>"']/g, char =>
    ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"})[char]);

  function inline(text) {
    const pattern = /`([^`\n]+)`|\*\*([^*\n]+)\*\*|\*([^*\n]+)\*|\[([^\]\n]+)\]\(([^\s)]+)\)/g;
    let result = "";
    let end = 0;
    for (const match of text.matchAll(pattern)) {
      result += html(text.slice(end, match.index));
      const [, code, strong, emphasis, label, url] = match;
      if (code) result += "<code>" + html(code) + "</code>";
      else if (strong) result += "<strong>" + inline(strong) + "</strong>";
      else if (emphasis) result += "<em>" + html(emphasis) + "</em>";
      else if (/^https?:\/\//i.test(url)) {
        result += '<a href="' + html(url) + '" target="_blank" rel="noopener noreferrer">' + html(label) + '</a>';
      } else result += html(match[0]);
      end = match.index + match[0].length;
    }
    return result + html(text.slice(end));
  }

  function markdown(text) {
    const lines = text.replace(/\r\n?/g, "\n").split("\n");
    const blocks = [];
    const listItem = /^( *)([-+*]|\d+[.)])\s+(.+)$/;
    const fence = /^\s*(`{3,}|~{3,})(?:[\w+-]+)?\s*$/;
    const heading = /^\s*(#{1,6})\s+(.+)$/;
    const divider = /^\s*(?:-{3,}|\*{3,}|_{3,})\s*$/;
    let index = 0;

    function readList(depth, ordered, nesting = 0) {
      const tag = ordered ? "ol" : "ul";
      const start = ordered ? Number(lines[index].match(listItem)[2].slice(0, -1)) : 1;
      let markup = "<" + tag + (start !== 1 ? ' start="' + start + '"' : "") + ">";
      while (index < lines.length) {
        const row = lines[index].match(listItem);
        if (!row || row[1].length !== depth || /^\d/.test(row[2]) !== ordered) break;
        index += 1;
        markup += "<li>" + inline(row[3]);
        while (index < lines.length) {
          const nested = lines[index].match(listItem);
          if (nested && nested[1].length > depth && nesting < 8) {
            markup += readList(nested[1].length, /^\d/.test(nested[2]), nesting + 1);
          } else if (lines[index].trim() && !nested && lines[index].match(/^ */)[0].length > depth) {
            markup += "<br>" + inline(lines[index].trim());
            index += 1;
          } else break;
        }
        markup += "</li>";
      }
      return markup + "</" + tag + ">";
    }

    while (index < lines.length) {
      const line = lines[index];
      if (!line.trim()) { index += 1; continue; }
      const code = line.match(fence);
      const title = line.match(heading);
      const bullet = line.match(listItem);
      if (code) {
        const body = [];
        index += 1;
        while (index < lines.length && !(lines[index].trim().startsWith(code[1]) && lines[index].match(fence))) {
          body.push(lines[index++]);
        }
        if (index < lines.length) index += 1;
        blocks.push("<pre><code>" + html(body.join("\n")) + "</code></pre>");
      } else if (title) {
        const level = Math.min(title[1].length + 2, 6);
        blocks.push("<h" + level + ">" + inline(title[2]) + "</h" + level + ">");
        index += 1;
      } else if (divider.test(line)) {
        blocks.push("<hr>");
        index += 1;
      } else if (bullet) {
        blocks.push(readList(bullet[1].length, /^\d/.test(bullet[2])));
      } else if (/^\s*>/.test(line)) {
        const quote = [];
        while (index < lines.length && /^\s*>/.test(lines[index])) quote.push(inline(lines[index++].replace(/^\s*> ?/, "")));
        blocks.push("<blockquote>" + quote.join("<br>") + "</blockquote>");
      } else {
        const paragraph = [inline(line)];
        index += 1;
        while (index < lines.length && lines[index].trim() && !fence.test(lines[index]) && !heading.test(lines[index]) &&
               !listItem.test(lines[index]) && !divider.test(lines[index]) && !/^\s*>/.test(lines[index])) {
          paragraph.push(inline(lines[index++]));
        }
        blocks.push("<p>" + paragraph.join("<br>") + "</p>");
      }
    }
    return blocks.join("");
  }

  async function events(response, consume) {
    if (!response.body) throw new Error("Браузер не получил поток ответа.");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let carry = "";
    try {
      while (true) {
        const {value, done} = await reader.read();
        if (done) break;
        carry += decoder.decode(value, {stream: true});
        let boundary;
        while ((boundary = /\r?\n\r?\n/.exec(carry))) {
          const record = carry.slice(0, boundary.index).split(/\r?\n/);
          carry = carry.slice(boundary.index + boundary[0].length);
          const event = record.find(line => line.startsWith("event:"))?.slice(6).trim();
          const payload = record.filter(line => line.startsWith("data:")).map(line => line.slice(5).trimStart());
          if (!event || !payload.length) continue;
          const data = JSON.parse(payload.join("\n"));
          if (event === "failure") throw new Error(data.message);
          await consume(event, data);
          if (event === "done") return data;
        }
      }
      throw new Error("Связь с приложением прервалась. Можно повторить запрос.");
    } finally {
      reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  }

  function viewport(scroll, jump, following = true) {
    const distance = () => Math.max(0, scroll.scrollHeight - scroll.clientHeight - scroll.scrollTop);
    const limit = 40;
    let anchor = null;
    let internal = null;
    let suspended = false;

    function updateJump() {
      jump.hidden = distance() <= limit;
    }
    function onScroll() {
      const top = scroll.scrollTop;
      if (internal !== null && Math.abs(top - internal) < 2) { internal = null; return; }
      internal = null;
      following = distance() <= limit;
      if (following) {
        anchor = null;
        suspended = false;
      }
      updateJump();
    }
    scroll.addEventListener("scroll", onScroll, {passive: true});
    function move(top) {
      if (Math.abs(scroll.scrollTop - top) < 1) return;
      scroll.scrollTop = top;
      internal = scroll.scrollTop;
    }
    function contentChanged() {
      if (following && !suspended) {
        const end = scroll.scrollHeight - scroll.clientHeight;
        let top = end;
        if (anchor) {
          const cap = scroll.scrollTop + anchor.getBoundingClientRect().top - scroll.getBoundingClientRect().top - 14;
          top = Math.max(scroll.scrollTop, Math.min(end, cap));
          if (end - top > limit) suspended = true;
        }
        move(top);
      }
      updateJump();
    }
    return {
      contentChanged,
      startTurn(node) { anchor = node; if (following) suspended = false; contentChanged(); },
      jumpToEnd() { following = true; suspended = false; anchor = null; contentChanged(); },
      isFollowing() { return following && !suspended; },
      destroy() { scroll.removeEventListener("scroll", onScroll); },
      updateJump,
    };
  }

  function reveal(text, paint, active) {
    if (document.hidden || matchMedia("(prefers-reduced-motion: reduce)").matches) {
      if (active()) paint(text);
      return Promise.resolve();
    }
    const duration = Math.min(1650, Math.max(150, text.length * 4));
    const letters = Array.from(text);
    // Chrome may pause animation frames in an occluded window. The completed
    // response and unlocked composer must never depend on another frame.
    return new Promise((resolve, reject) => {
      let start, frameId, finished = false, previous = 0;
      const deadline = setTimeout(finish, duration + 200);
      document.addEventListener("visibilitychange", finish);
      function finish() {
        if (finished) return;
        finished = true;
        clearTimeout(deadline);
        cancelAnimationFrame(frameId);
        document.removeEventListener("visibilitychange", finish);
        try {
          if (active()) paint(text);
          resolve();
        } catch (error) { reject(error); }
      }
      function frame(time) {
        if (finished) return;
        start ??= time;
        const count = Math.max(4, Math.round((time - start) / duration * letters.length));
        if (!active() || count >= letters.length) return finish();
        if (count > previous) {
          paint(letters.slice(0, count).join(""));
          previous = count;
        }
        frameId = requestAnimationFrame(frame);
      }
      frameId = requestAnimationFrame(frame);
    });
  }

  return {markdown, events, viewport, reveal};
})();
