"""Local live 3D fly / Python laboratory: python -m experiments.live_fly."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import threading
from urllib.parse import urlparse

from flycore.live_session import LiveSession

ROOT = Path(__file__).resolve().parents[1]/"ui"
ASSETS = {"/":"index.html", "/app.js":"app.js", "/fly.js":"fly.js", "/style.css":"style.css",
          "/brain.js":"brain.js", "/i18n.js":"i18n.js",
          "/vendor/three.module.js":"vendor/three.module.js", "/vendor/three.core.js":"vendor/three.core.js"}


def handler_for(session):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, content, kind="application/json; charset=utf-8"):
            if isinstance(content,dict):
                content=json.dumps(content,ensure_ascii=False,allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type",kind); self.send_header("Content-Length",str(len(content)))
            self.send_header("Cache-Control","no-store")
            self.send_header("X-Content-Type-Options","nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'")
            try:
                self.end_headers(); self.wfile.write(content)
            except ConnectionError:
                # A closed browser connection is not a simulation failure.
                return

        def allowed(self):
            port=self.server.server_port
            allowed={f"127.0.0.1:{port}",f"localhost:{port}"}
            return self.headers.get("Host") in allowed and self.headers.get("Origin") in (None,*["http://"+h for h in allowed])

        def do_GET(self):
            if not self.allowed():
                return self.reply(403,{"error":"Local origin required"})
            path=urlparse(self.path).path
            if path=="/api/state":
                return self.reply(200,session.snapshot())
            if path=="/api/brain":
                with session.lock:
                    return self.reply(200,session.geometry)
            if path not in ASSETS:
                return self.reply(404,{"error":"Not found"})
            asset=ROOT/ASSETS[path]
            kind="text/javascript" if asset.suffix==".js" else mimetypes.guess_type(str(asset))[0] or "application/octet-stream"
            self.reply(200,asset.read_bytes(),kind+"; charset=utf-8")

        def do_POST(self):
            if not self.allowed():
                return self.reply(403,{"error":"Local origin required"})
            if self.path!="/api/control":
                return self.reply(404,{"error":"Not found"})
            try:
                length=int(self.headers.get("Content-Length","0"))
                if not 0 < length <= 4096 or self.headers.get("Content-Type","").split(";")[0]!="application/json":
                    raise ValueError("Invalid request")
                payload=json.loads(self.rfile.read(length))
                if not isinstance(payload,dict):
                    raise ValueError("JSON object required")
                self.reply(200,session.command(payload))
            except (ValueError,TypeError) as error:
                self.reply(400,{"error":str(error)})
            except Exception as error:
                with session.lock:
                    session.running=False; session.error=str(error); session.phase="error"; session.revision+=1
                self.reply(500,{"error":str(error)})

        def log_message(self,*args):
            pass
    return Handler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--pilot",default="data/runs/readout-dependence/scaled_bias")
    parser.add_argument("--output",default="data/runs/live-python")
    parser.add_argument("--fresh",action="store_true",help="Start a new branch from the research model instead of resuming")
    args=parser.parse_args()
    session=LiveSession(args.pilot,args.output,resume=not args.fresh)
    server=ThreadingHTTPServer(("127.0.0.1",args.port),handler_for(session))
    server.daemon_threads=True
    threading.Thread(target=session.work,daemon=True).start()
    print(f"FlyCode ready: http://127.0.0.1:{server.server_port} (paused; real MaleCNS graph)",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        session.closed.set(); server.server_close()


if __name__=="__main__":
    main()
