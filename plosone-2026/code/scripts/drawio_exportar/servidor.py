#!/usr/bin/env python3
"""Servidor local (só 127.0.0.1) para abrir um .drawio no editor embutido do diagrams.net e exportar PNG/SVG.

Uso:  python3 -I servidor.py paper/figures/fig1_overview.drawio [--porta 8766]
Abra http://localhost:8766/ (no navegador da IA ou no seu), confira a figura e clique "Exportar PNG", ou chame
exportar('png') pelo console. O arquivo sai ao lado do .drawio (fig1_overview.png), com o diagrama embutido
(reabre editável no diagrams.net). Nada é enviado ao servidor do diagrams.net: o XML vai do servidor local para o
iframe por postMessage, e a exportação volta pelo mesmo caminho.
"""
import argparse
import base64
import functools
import http.server
from pathlib import Path

AQUI = Path(__file__).resolve().parent


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, drawio=None, **k):
        self.drawio = drawio
        super().__init__(*a, directory=str(AQUI), **k)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        if self.path.split("?")[0] == "/diagrama.drawio":
            dados = self.drawio.read_bytes()
            self.send_response(200); self.send_header("Content-Type", "application/xml"); self.end_headers()
            self.wfile.write(dados); return
        super().do_GET()

    def do_POST(self):
        if not self.path.startswith("/salvar"):
            return self.send_error(404)
        fmt = "svg" if "formato=svg" in self.path else "png"
        corpo = self.rfile.read(int(self.headers["Content-Length"])).decode()
        dados = corpo.split(",", 1)[1] if corpo.startswith("data:") else corpo
        destino = self.drawio.with_suffix("." + fmt)
        destino.write_bytes(base64.b64decode(dados))
        self.send_response(200); self.end_headers()
        self.wfile.write(f"salvo: {destino.name}".encode())


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("drawio")
    p.add_argument("--porta", type=int, default=8766)
    a = p.parse_args()
    d = Path(a.drawio).resolve()
    print(f"http://localhost:{a.porta}/  →  exporta para {d.with_suffix('.png')}")
    http.server.ThreadingHTTPServer(("127.0.0.1", a.porta), functools.partial(H, drawio=d)).serve_forever()


if __name__ == "__main__":
    main()
