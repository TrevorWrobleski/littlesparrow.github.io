# Little Sparrow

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
- One species model with a setting for each of four regions
- Human review and correction of recorded observations
- Species richness, diversity, and activity analysis
- Annotated wildlife films and photographic visitor summaries

## Photograph evaluation

The four-region species model names 877 birds.
A regional setting keeps the names that belong
in that place. After that list is applied, the
held-out photographs give:

| Region | Named species | Top-1 | Top-3 | Top-5 |
|---|---:|---:|---:|---:|
| East | 453 | 91.1% | 96.8% | 97.8% |
| West | 595 | 90.4% | 96.5% | 97.7% |
| Central | 550 | 90.8% | 96.7% | 97.7% |
| Britain to Poland | 402 | 89.0% | 95.9% | 97.3% |

Each setting names the species on that region's
list.

## Regional precision and coverage

| Region | Precision when named | Coverage |
|---|---:|---:|
| East | 95.1% | 92.7% |
| West | 95.1% | 91.5% |
| Central | 95.0% | 92.2% |
| Britain to Poland | 95.0% | 89.1% |

Without a regional mask, the same test set of
95,270 photographs is 88.5% top-1, 95.7% top-3,
and 97.0% top-5 across 878 classes.

These figures describe held-out iNaturalist
photographs. Field evaluation of feeder
recordings is ongoing.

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

These results describe the initial reference
photograph evaluation of 157 named species.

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
