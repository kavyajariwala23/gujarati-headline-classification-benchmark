# Pretraining provenance and disclosure checklist

| Item | IndicBERT v2 MLM-only | mBERT cased |
|---|---|---|
| Checkpoint | `ai4bharat/IndicBERTv2-MLM-only` | `google-bert/bert-base-multilingual-cased` |
| Original source | Doddapaneni et al., ACL 2023 | Devlin et al., NAACL 2019 plus Google's multilingual model documentation |
| Pretraining text | IndicCorp v2, with Wikipedia/OSCAR material described by the paper | Wikipedia dumps from 104 languages |
| Published overall corpus | IndicCorp v2: 20.920 billion tokens across 24 languages | Exact total tokens for the multilingual checkpoint not reported in the checked primary sources |
| Published Gujarati amount | IndicCorp v2 table: 901 million Gujarati tokens | Gujarati included; exact Gujarati token or row count not reported |
| Language balancing | Upsampling with temperature coefficient 0.3 | Exponentially smoothed language sampling, exponent 0.7 |
| Pretraining objective | Selected checkpoint is MLM-only | MLM and NSP are described in the model card; distinguish this from the MLM-only IndicBERT checkpoint |
| Architecture | 12 layers, 768 hidden, 12 heads, 250K WordPiece vocabulary; paper reports 278M parameters | 12 layers, 768 hidden, 12 heads, shared WordPiece vocabulary near 110K |
| Config-derived BERT backbone parameters | 278,041,344 including the pooler | 177,853,440 including the pooler |
| Parameter-count caveat | The paper rounds this to 278M; verify a pinned loaded checkpoint. An MLM-only checkpoint may not have a trained pooler. | Google README says 110M, while the IndicBERT v2 paper says 172M and HF rounds to 0.2B. The 177,853,440 figure follows the public 119,547-token checkpoint configuration; verify a pinned loaded checkpoint and distinguish newly initialized heads. |
| Exact distinct Gujarati pretraining rows/exposures | Not reported; 901M tokens are a corpus count, and resampling changes exposures | Not reported |

**Do not state** that the models saw 26,472 Gujarati headlines during pretraining. That number is the paper-reported SHC training split available for **our downstream fine-tuning**. At a budget of fraction `f`, the downstream labeled rows are approximately `round(26472*f)` before the actual-file audit.

**Publication caveat:** IndicCorp emphasizes news sources, so pretraining overlap with L3Cube-IndicNews may be possible. Public summary sources do not allow us to certify that no test headline appeared during pretraining. The study compares complete pretrained checkpoints, not an isolated causal effect of model architecture or language focus.

## Primary sources

- IndicBERT v2 and IndicCorp v2 paper: https://aclanthology.org/2023.acl-long.693/ ; see Table 3 and Section 5 / Appendix C.
- IndicBERT v2 checkpoint card: https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only
- BERT paper: https://aclanthology.org/N19-1423/
- Google multilingual BERT documentation: https://github.com/google-research/bert/blob/master/multilingual.md
- mBERT checkpoint card: https://huggingface.co/google-bert/bert-base-multilingual-cased
- IndicBERT v2 configuration: https://huggingface.co/ai4bharat/IndicBERTv2-MLM-only/blob/main/config.json
- mBERT configuration: https://huggingface.co/google-bert/bert-base-multilingual-cased/blob/main/config.json
- SHC dataset paper: https://aclanthology.org/2023.icon-1.37/
- Author dataset repository and license: https://github.com/l3cube-pune/indic-nlp
