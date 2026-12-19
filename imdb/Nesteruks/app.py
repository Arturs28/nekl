"""Start the native Review Studio desktop app."""

if __name__ == "__main__":
    try:
        from desktop import main
        exit_code = main()
    except Exception:
        from pathlib import Path
        import sys
        import traceback
        folder = Path(__file__).resolve().parent / ".cache"
        folder.mkdir(exist_ok=True)
        (folder / "desktop-error.log").write_text(traceback.format_exc(), encoding="utf-8")
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None,
                "Review Studio could not start. Run run.cmd check to check Python and packages. Details are saved in Nesteruks/.cache/desktop-error.log.",
                "Review Studio", 0x10)
        else:
            traceback.print_exc()
        exit_code = 1
    raise SystemExit(exit_code)
