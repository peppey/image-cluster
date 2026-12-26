"""Nativer Ordnerdialog in eigenem Prozess (tkinter blockiert sonst den Server / braucht Main-Thread)."""
import os
import sys


def main() -> int:
    try:
        import tkinter
        from tkinter import filedialog
        root = tkinter.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        if len(sys.argv) > 1 and sys.argv[1] in ("--file", "--pick-file", "--checksum"):
            checksum = sys.argv[1] == "--checksum"
            path = filedialog.askopenfilename(
                title=sys.argv[2] if len(sys.argv) > 2 else "ONNX-Modell wählen",
                filetypes=([("SHA-256-Prüfsumme", "*.sha256"), ("Textdatei", "*.txt"),
                            ("Alle Dateien", "*.*")]
                           if checksum else
                           [("ONNX-Modell", "*.onnx"), ("Alle Dateien", "*.*")])
            )
        else:
            path = filedialog.askdirectory(title=sys.argv[1] if len(sys.argv) > 1 else "Ordner wählen")
        root.destroy()
    except Exception as exc:  # kein Display / kein tkinter
        print(f"ERROR:{exc}", file=sys.stderr)
        return 2
    try:
        os.write(1, (path or "").encode() + b"\n")  # direkt auf fd 1: funktioniert auch in GUI-Builds
    except OSError:
        print(path or "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
