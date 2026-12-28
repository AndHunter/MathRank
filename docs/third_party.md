# Third-party notices

MathRank's authored code and original documentation are distributed under the root [MIT license](../LICENSE). The wording of the original public demo prompts is separately released under [CC0 1.0](../data/demo/README.md). Short excerpts and case texts from upstream MathNet/MathNet-Retrieve that appear in historical research reports remain subject to the upstream data terms; the root MIT license does not relicense those source problems.

The local web interface bundles **KaTeX 0.16.28** JavaScript, CSS, and fonts from the [KaTeX npm package](https://www.npmjs.com/package/katex/v/0.16.28), licensed under MIT. Its unmodified license text is included at [`src/api/static/vendor/katex/LICENSE`](../src/api/static/vendor/katex/LICENSE). This avoids a runtime CDN dependency.

Research datasets and pretrained models are **not** bundled with this release. Their own terms apply:

| Resource | Published license pointer |
| --- | --- |
| [MathNet](https://huggingface.co/datasets/ShadenA/MathNet) | Dataset card: CC BY 4.0, with individual source-rights caveat. |
| [MathNet-Retrieve](https://huggingface.co/datasets/ShadenA/MathNet-Retrieve) | Dataset card: CC BY 4.0. |
| [multilingual E5-small](https://huggingface.co/intfloat/multilingual-e5-small) | Model card: MIT. |
| [BGE-M3](https://huggingface.co/BAAI/bge-m3) | Model card: MIT. |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | Model card: Apache 2.0. |

The pinned revisions and weight checksums are in [`data/manifest.json`](../data/manifest.json) and model configuration/manifests. Verify upstream terms before redistributing any source problem, dataset snapshot, or derived model weights.
