"""Convert a trusted legacy checkpoint on a supported PyTorch runtime."""
import argparse
from pathlib import Path
from paranam.safe_checkpoint import load_checkpoint, save_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.destination.exists() or args.source.resolve() == args.destination.resolve():
        parser.error("Choose a new destination; the source checkpoint is never overwritten.")
    state = load_checkpoint(args.source)
    save_checkpoint(state, args.destination)
    print("Converted checkpoint:", args.destination)


if __name__ == "__main__":
    main()
