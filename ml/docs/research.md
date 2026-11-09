# Why this approach

[Quick start](../README.md) · [Results](results.md) · [Status](status.md)

## Starting point

Andrew's original notebook compared whole-photo DINOv2 and SigLIP similarities on six photos of two objects. It did not establish a reliable identity decision. Those private photos are unavailable, so our later tests are not a direct before/after evaluation on the same images.

Broader tests showed that object-centric inputs help recognition in clutter. Perception now supplies those crops; our maintained stage concentrates on identity, storage, and rejecting look-alikes.

## Prior work

| Reference | What we take from it |
|---|---|
| [ObjectFinder](https://arxiv.org/abs/2412.03118) | Category detection and navigation are separate from recognizing an owner's particular item. |
| [Microsoft Find My Things](https://www.microsoft.com/en-us/research/story/find-my-things/) | Teach personal items from several views and compare against saved references. |
| [ORBIT research code](https://github.com/microsoft/ORBIT-Dataset) | Clean enrollment videos followed by cluttered query videos are a useful evaluation pattern. Released checkpoint links were inaccessible during this project's investigation. |
| Andrew's *Storing and Reusing Personal-Item Embeddings* report | SQLite storage, several examples per item, model-version checks, confirmed updates, and a clear perception/ML hand-off. |

## Model reasoning

DINOv2 provides visual features; SigLIP and MobileCLIP were trained with image/text supervision. In our PODS tests, the latter models performed well on look-alikes with different logos or printed details. Masks also improved recognition. These observations support testing text-aligned encoders and background masking, but do not isolate why they help.

The weighted DINOv2/SigLIP combination is the current experimental default. Larger SigLIP models improved the crop benchmark further. Size, training data, and input resolution changed together, so the tests do not prove that resolution alone caused the gain.

Training experiments favored augmenting enrollment photos and fitting a small head on frozen features. With three photos per item, partial backbone tuning and a tiny detector did not outperform that recipe. This result applies to the tested setup, not every possible fine-tuning method.

## Research scope

The initial feedback—research pretrained approaches, run a pipeline, record promising options, and stay in Python—has been addressed. The remaining work is integration and evaluation on actual team captures. Published Microsoft results and our ORBIT-India proxy use different protocols; similar-looking percentages do not establish equal performance.
