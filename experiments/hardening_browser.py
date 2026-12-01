"""Additional browser checkpoints with a local streaming fixture and an isolated database."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from experiments.browser_check import StreamingFixture, complete_diagnostic, fit, server


def main():
    from playwright.sync_api import expect, sync_playwright

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chromium")
    args = parser.parse_args()
    with TemporaryDirectory() as directory, sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=args.chromium)
        page = browser.new_page(viewport={"width": 1280, "height": 800})
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        with server(Path(directory) / "browser.sqlite3", StreamingFixture()) as base:
            page.goto(base)
            page.get_by_role("button", name="Создать ассистента", exact=True).click()
            page.locator('#modal input[name="name"]').fill("Проверка длинного проекта")
            page.get_by_role("button", name="Создать проект").click()
            complete_diagnostic(page)
            box = page.get_by_role("textbox", name="Ваш ответ или вопрос")
            send = page.get_by_role("button", name="Отправить", exact=True)
            marker = "<em>это текст</em>"
            text = ("Длинная заметка " + "данные " * 300)[:2000-len(marker)] + marker
            box.fill(text)
            box.press("Enter")
            send.wait_for()
            expect(page.get_by_text("это текст", exact=False).first).to_be_attached()
            assert not page.locator(".message-text em").count()
            print("B01: длинное сообщение, клавиша Enter и HTML-подобный текст")
            box.fill("Расскажи подробнее")
            box.press("Enter")
            box.press("Enter")
            stop = page.get_by_role("button", name="Остановить ответ")
            stop.wait_for()
            page.get_by_role("button", name="Мой ассистент", exact=True).click()
            expect(page.locator("#assistant-drawer")).to_be_visible()
            page.keyboard.press("Escape")
            expect(page.locator("#assistant-drawer")).to_be_hidden()
            expect(page.get_by_text("Расскажи подробнее", exact=True)).to_have_count(1)
            print("B02: быстрый повтор отправки, карточка во время потока и Escape")
            page.reload()
            expect(box).to_be_visible()
            page.wait_for_function("""async () => {
                const route = document.querySelector('.workspace');
                if (!route) return false;
                const id = location.hash.split('/').find(part => /^[a-f0-9]{32}$/.test(part));
                if (!id) return false;
                const project = await (await fetch('/api/projects/' + id)).json();
                return project.messages.filter(item => item.text === 'Расскажи подробнее').length === 1
                    && project.messages.at(-1)?.role === 'tutor';
            }""", timeout=10000)
            page.reload()
            expect(page.get_by_text("Расскажи подробнее", exact=True)).to_have_count(1)
            expect(box).to_be_visible()
            print("B03: перезагрузка во время потока, одна реплика и восстановление диалога")
            t = perf_counter()
            page.set_viewport_size({"width": 390, "height": 700})
            fit(page)
            box.focus()
            expect(box).to_be_focused()
            print(f"B04: мобильная ширина и доступность ввода ({(perf_counter()-t)*1000:.0f} мс)")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
