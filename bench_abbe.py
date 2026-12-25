"""Compatibility entry point for the default Abbe benchmark."""
import sys
from benchmark import main

if __name__ == "__main__":
    sys.argv.extend(["--model", "Abbe"])
    main()
