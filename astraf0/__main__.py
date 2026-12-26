import argparse

import torch
import torchaudio

from .model import AstraF0


def main():
    parser = argparse.ArgumentParser(description="Estimate lead vocal pitch at 100 Hz.")
    parser.add_argument("audio", help="input audio file")
    parser.add_argument("csv", help="output CSV file")
    parser.add_argument("--device", default="cpu", help="PyTorch device (default: cpu)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.06,
        help="voicing threshold (default: 0.06)",
    )
    parser.add_argument(
        "--period-weight",
        type=float,
        default=0.0,
        help="period refinement weight (default: 0)",
    )
    args = parser.parse_args()

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = AstraF0().to(args.device)
    audio, sr = torchaudio.load(args.audio)
    f0, confidence = model(
        audio.mean(0), sr, threshold=args.threshold, period_weight=args.period_weight
    )

    with open(args.csv, "w", encoding="utf-8") as out:
        out.write("time_s,f0_hz,confidence\n")
        for i, (hz, score) in enumerate(zip(f0.tolist(), confidence.tolist())):
            out.write(f"{i / 100:.2f},{hz:.5f},{score:.6f}\n")


if __name__ == "__main__":
    main()
