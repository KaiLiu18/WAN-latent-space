#!/usr/bin/env python3
from __future__ import annotations

import argparse

from wan.features.io import load_tensor
from wan.features.pca import load_pca, project_feature_to_rgb, write_rgb_video


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a feature tensor as PCA RGB video.")
    parser.add_argument("--feature", required=True)
    parser.add_argument("--pca", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--scale", type=int, default=16)
    args = parser.parse_args()

    feature = load_tensor(args.feature)
    projector = load_pca(args.pca)
    rgb = project_feature_to_rgb(feature, projector)
    write_rgb_video(rgb, args.output, fps=args.fps, scale=args.scale)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
