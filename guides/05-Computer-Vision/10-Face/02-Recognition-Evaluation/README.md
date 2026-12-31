# Face embeddings and evaluation

**Start here:** [One-shot learning diagrams](https://gogl3.github.io/articles/2021-03/one_shot), [ArcFace walkthrough](https://learnopencv.com/face-recognition-with-arcface/) and the [recognition survey](https://arxiv.org/abs/2212.13038). Then draw two classes as arcs on a unit circle.

| Method | Training signal | Interview detail |
|---|---|---|
| [FaceNet](https://arxiv.org/abs/1503.03832) | Push the negative farther from the anchor than the positive by a margin. | Easy triplets contribute zero loss. Mining changes the effective training distribution. |
| [CosFace](https://arxiv.org/abs/1801.09414) | Target logit `s * (cos(theta) - m)` | Fixed margin in cosine space. |
| [ArcFace](https://arxiv.org/abs/1801.07698) | Target logit `s * cos(theta + m)` | Fixed angular margin during training. At inference compare normalized embeddings, without adding the margin. |
| [MagFace](https://arxiv.org/abs/2103.06627) and [AdaFace](https://arxiv.org/abs/2204.00964) | Incorporate feature magnitude into the learning objective. | Compare quality handling under blur and low resolution. An arbitrary model's norm is not a calibrated quality score. |

For unit vectors, squared Euclidean distance is `2 - 2 * cosine_similarity`. A cosine threshold of `0.8` corresponds to squared distance `0.4`, not distance `0.4`.

**Verification (1:1):** Choose a similarity threshold on validation impostor pairs for a target false match rate (FMR). Freeze it. On identity-disjoint test data report false non-match rate (FNMR), FMR, failure to acquire and uncertainty. At FMR `1e-5`, 10,000 impostor trials are far too few to characterize the tail. See [NIST FRTE](https://pages.nist.gov/frvt/html/frvt11.html).

**Identification (1:N):** Returning the nearest neighbour does not mean the person is enrolled. Test unknown probes, measure false positive identification rate at the actual gallery size and separate retrieval misses from verification errors. With independent impostor comparisons, `1 - (1 - FMR)^N` illustrates the multiple-comparison effect; real scores are correlated, so measure it.

**Practise:** Use synthetic score distributions, not scraped faces. Compare global and subgroup error rates at one fixed threshold. Track consent, retention and deletion of embeddings. Read [bias evaluation](https://arxiv.org/abs/2305.00817), [pose and age variation](https://arxiv.org/abs/1710.08092), [Face Transformer](https://arxiv.org/abs/2103.14803) and [TransFace](https://arxiv.org/abs/2308.10133).
