# Little Sparrow

**A camera, a microphone, and a little statistics.**

A naturalist's notebook for the birds visiting my feeders.

[Visit Little Sparrow →](https://trevorwrobleski.github.io/littlesparrow.github.io/)

---

## About

I feed birds at my home and became curious about how much
of the activity at my feeders I actually get to observe.

Which species visit most frequently? When do they arrive?
How long do they stay? How does the community change
throughout the year?

Little Sparrow is my attempt to answer these questions
through computer vision, acoustic identification, and
statistical modeling.

The project produces annotated wildlife films, photographic
visitor records, and ecological summaries.

## Features

- Multi-object wildlife detection and visit tracking
- Two-stage animal and bird species classification
- Frozen BioCLIP 2 visual embeddings
- Temperature-calibrated identification confidence
- Explicit identification of birds outside the named vocabulary
- BirdNET acoustic identification
- Visit-level visual and acoustic evidence fusion
- Regional and habitat-specific species profiles
- Human review and correction of recorded observations
- Species richness, diversity, and activity analysis
- Annotated wildlife films and photographic visitor summaries

## Initial photograph evaluation

| Metric | Result |
|---|---:|
| Reference photographs | 58,570 |
| Named bird species | 157 |
| Additional other-bird species | 78 |
| Test photographs | 8,786 |
| Named-species precision | 95.0% |
| Top-1 classification accuracy | 94.3% |
| Top-3 classification accuracy | 98.2% |
| Animal-type classification accuracy | 97.1% |

These results describe the initial reference photograph
evaluation. Field evaluation and regional expansion are
ongoing.

## Technology

Python · PyTorch · BioCLIP 2 · YOLO11 · BirdNET · OpenCV
· NumPy · SciPy · SQLite · FFmpeg · ONNX · TensorRT

Deployment target: NVIDIA Jetson Orin Nano.

## Repository

This repository contains the public Little Sparrow
project website and selected media.

## Author

**Trevor L. Wrobleski**

[Personal website](https://trevorwrobleski.github.io/)

[GitHub](https://github.com/trevorwrobleski)
