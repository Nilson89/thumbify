"""Start: python -m thumbify  (öffnet die Oberfläche unter http://127.0.0.1:7860)."""
import argparse
import webbrowser

from .server import run


def main() -> None:
    ap = argparse.ArgumentParser(prog="thumbify")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--kein-browser", action="store_true")
    a = ap.parse_args()
    if not a.kein_browser:
        webbrowser.open(f"http://{a.host}:{a.port}")
    run(a.host, a.port)


if __name__ == "__main__":
    main()
