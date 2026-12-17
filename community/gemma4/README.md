# OSWorld-G evaluation of Gemma 4 26B-A4B with a GUI grounding adapter

**Benchmark submission created by Colin McDonough** ([ColinM-sys](https://github.com/ColinM-sys)).

I’d like to contribute a self-reported result of **334/564 (59.22%)** on the original instructions in [OSWorld-G.json](https://github.com/xlang-ai/OSWorld-G/blob/main/benchmark/OSWorld-G.json).

| Evaluation | Correct |
|---|---:|
| Overall | 334/564 (59.22%) |
| Visible | 319/510 (62.55%) |
| Refusal | 15/54 (27.78%) |
| Bbox | 284/470 (60.43%) |
| Polygon | 35/40 (87.50%) |
| Text matching | 200/261 (76.63%) |
| Element recognition | 190/330 (57.58%) |
| Layout understanding | 151/253 (59.68%) |
| Fine grained manipulation | 80/149 (53.69%) |

The four skill categories overlap. The overall score counts each question once.

## Evaluation

I used the [Gemma 4 26B-A4B grounding adapter](https://huggingface.co/cmcdonough/halo-gemma-ft-release) at half strength (Mixture C), merged in BF16. One greedy generation per question, 1,120 image tokens, up to 48 generated tokens. Every example received the same prompt template, including the option to return two negative coordinates. Invalid responses counted as misses (0 total). I converted the predicted point from a 0–1000 grid to a normalized point and applied the upstream GroundingEval._eval function. This was a local GPU run with no action execution.

```text
Task: <instruction>
Reply with only the point to click, as JSON {"x": <0-1000>, "y": <0-1000>}, where x runs left to right and y top to bottom across the screenshot. If the requested target is absent, return {"x": -1, "y": -1}.
```

## Prior exposure and reproducibility

The [working paper](https://huggingface.co/spaces/cmcdonough/halo-gemma-ft-writeup) describes training and an earlier 510-target experiment. Those 510 targets informed the adapter strength choice. The earlier run used a click-only prompt and an MMInstruction release with 510 targets. Its 315/510 becomes 316/510 when the same saved predictions are rescored against current upstream annotations. The sole flipped result was R5CJC9VSAF-2, where the top of the target box changed from y=762.63 to y=745.35. All 510 instruction strings match. This follow-up evaluates all 564 original instructions with a refusal option. It is a tuned-only result. There is no matched full-set baseline or claim of improvement over a full-set baseline.

The annotations, category labels, all 251 distinct screenshots, and reference scorer match [upstream revision daa6bd8](https://github.com/xlang-ai/OSWorld-G/tree/daa6bd8e0e629f0917ad2984df930bf0bd967540). I confirmed all 564 judgments using both normalized coordinates and absolute image pixels.


## Recheck the score

From the root of this evidence checkout, install Pillow and datasets and run `python -m community.gemma4.rescore`. The script checks the saved replies in benchmark order with the upstream evaluator. Expected output is `334/564 (59.22%)`. No GPU is required for rescoring.

For inference I used Google Gemma 4 26B-A4B-it with Mixture C at 0.5 strength. The released `mix4-half/checkpoint-1873` adapter already incorporates the scaling. Apply it once at its default strength. The run used a DGX Spark, Transformers 5.19.0, PyTorch 2.14.0+cu130, batch size 1 and seed 0. This is a single-model screenshot grounding evaluation.
