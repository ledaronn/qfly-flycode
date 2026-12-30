"""Start an isolated local lab server, verify EN/TR UI, and capture English screenshots."""

from http.server import ThreadingHTTPServer
from pathlib import Path
import threading

from playwright.sync_api import sync_playwright

from flycore.live_session import LiveSession
from .live_fly import handler_for


def main():
    out = Path('docs/assets')
    out.mkdir(parents=True, exist_ok=True)
    session = LiveSession(output=Path('data/tmp/ui-en-capture'), resume=False)
    server = ThreadingHTTPServer(('127.0.0.1', 0), handler_for(session))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{port}'
    errors = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path='C:/Program Files/Google/Chrome/Application/chrome.exe',
                headless=True,
                args=['--use-angle=swiftshader', '--enable-unsafe-swiftshader'],
            )
            page = browser.new_page(viewport={'width': 1440, 'height': 900}, device_scale_factor=1)
            page.on('pageerror', lambda e: errors.append(str(e)))
            page.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None)
            page.goto(base, wait_until='domcontentloaded')
            page.wait_for_function("() => document.getElementById('neurons').textContent === '10,000'")
            page.request.post(base + '/api/control', data={'action': 'reset', 'task': 'arithmetic'})
            assert page.evaluate("() => document.documentElement.lang") == 'en'
            assert page.title() == 'FlyCode — Live Lab'
            assert page.locator('#brain-scene canvas').count() == 1
            assert page.locator('#scene canvas').count() == 1

            # Step through a complete episode so code, tests, policy, and spikes are all populated cleanly
            for _ in range(12):
                res = page.request.post(base + '/api/control', data={'action': 'step'}).json()
                page.wait_for_timeout(150)
                if res.get('result'):
                    break
            page.wait_for_timeout(700)
            assert page.locator('#message').is_hidden(), page.locator('#message').text_content()

            page.screenshot(path=str(out / 'desktop.png'), full_page=True)
            page.locator('.brain-panel').screenshot(path=str(out / 'brain-live.png'))
            page.locator('.workspace').screenshot(path=str(out / 'fly-3d.png'))

            page.click('#brain-focus')
            page.wait_for_timeout(450)
            page.locator('#brain-scene').screenshot(path=str(out / 'full-cns.png'))
            page.click('#brain-focus')

            # Verify EN -> TR -> EN live toggle
            page.click('[data-lang-btn="tr"]')
            page.wait_for_timeout(200)
            assert page.evaluate("() => document.documentElement.lang") == 'tr'
            assert 'Başlat' in page.locator('#start').text_content()
            assert page.locator('#neurons').text_content() == '10.000'

            page.click('[data-lang-btn="en"]')
            page.wait_for_timeout(200)
            assert page.evaluate("() => document.documentElement.lang") == 'en'
            assert 'Start' in page.locator('#start').text_content()
            browser.close()
    finally:
        server.shutdown()
        server.server_close()

    assert not errors, f'UI console/page errors: {errors}'
    print('Captured English screenshots and verified EN/TR toggle with 0 errors!')


if __name__ == '__main__':
    main()
