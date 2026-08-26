#!/usr/bin/env python
import sys
import os
import subprocess

if __name__ == "__main__":
    # If --cli flag is passed, launch the CLI directly
    if "--cli" in sys.argv:
        from src.cli import main
        sys.argv.remove("--cli")
        main()
    else:
        # Launch Streamlit app by default
        streamlit_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "streamlit_app.py")
        cmd = [sys.executable, "-m", "streamlit", "run", streamlit_script]
        print(f"Launching Streamlit Frontend: {' '.join(cmd)}")
        subprocess.run(cmd)
