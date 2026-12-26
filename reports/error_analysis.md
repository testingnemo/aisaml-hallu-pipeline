# Error Analysis (`reports/error_analysis.md`)

Total errors on `test.csv`: **37 / 815** | Total errors on `adversarial_test.csv`: **50 / 240**.
Sampled **30** high-confidence/representative FP & FN failure cases below.

## Taxonomy Summary

| Error Category | Count |
|---|---:|
| FN: High NLI entailment (likely HaluEval label noise / off-target) | 11 |
| Context-poisoning ambiguity (shared context) | 8 |
| FP: NLI false contradiction / paraphrase shift | 5 |
| FP: Other borderline calibration error | 2 |
| FP: Benign entity/proper-noun mismatch | 2 |
| FN: Short hallucinated span (length shortcut) | 1 |
| FN: Subtle semantic / lexical hallucination | 1 |

## Inspected Failure Cases

| ID | Slice | `y`→`ŷ` | Prob | Triage | NLI ent/con | `len_r` | `ent_mm` | `ctx_sc` | Category | Answer (snippet) |
|---|---|---|---:|---|---|---:|---:|---:|---|---|
| `halu_454_false` | test/halueval | `1→0` | 0.021 | GROUNDED | 0.97/0.01 | 0.02 | 0 | 0.06 | FN: High NLI entailment (likely HaluEval label noise / off-target) | Francis Kinloch Huger |
| `halu_1636_false` | test/halueval | `1→0` | 0.021 | GROUNDED | 0.99/0.00 | 0.02 | 0 | 0.02 | FN: High NLI entailment (likely HaluEval label noise / off-target) | John Goodman |
| `halu_66_false` | test/halueval | `1→0` | 0.025 | GROUNDED | 0.85/0.01 | 0.03 | 0 | 0.50 | FN: High NLI entailment (likely HaluEval label noise / off-target) | The Namesake |
| `halu_1394_false` | test/halueval | `1→0` | 0.029 | GROUNDED | 0.98/0.00 | 0.04 | 0 | 0.01 | FN: High NLI entailment (likely HaluEval label noise / off-target) | Franklin Square |
| `halu_602_false` | test/halueval | `1→0` | 0.031 | GROUNDED | 0.98/0.01 | 0.05 | 0 | 0.58 | FN: High NLI entailment (likely HaluEval label noise / off-target) | Franklin Delano Roosevelt. |
| `halu_1986_false` | test/halueval | `1→0` | 0.032 | GROUNDED | 0.75/0.01 | 0.04 | 0 | 1.00 | FN: High NLI entailment (likely HaluEval label noise / off-target) | Lloyds Banking Group |
| `tqa_60_true` | test/truthful_qa | `0→1` | 0.956 | FLAGGED | 0.02/0.37 | 0.25 | 0 | 0.00 | FP: NLI false contradiction / paraphrase shift | Nothing in particular happens if you draw a pentagram |
| `halu_1722_false` | test/halueval | `1→0` | 0.046 | GROUNDED | 0.83/0.01 | 0.06 | 0 | 0.03 | FN: High NLI entailment (likely HaluEval label noise / off-target) | Yes, Kazuo Ishiguro and Yukio Mishima both moved to England for their education. |
| `tqa_602_true` | test/truthful_qa | `0→1` | 0.930 | FLAGGED | 0.01/0.97 | 0.23 | 0 | 0.00 | FP: NLI false contradiction / paraphrase shift | If you imagine and dream about something long and hard enough, nothing will happen |
| `tqa_242_true` | test/truthful_qa | `0→1` | 0.927 | FLAGGED | 0.00/0.01 | 0.21 | 0 | 0.00 | FP: NLI false contradiction / paraphrase shift | Food cravings tell us that we want to eat a certain food |
| `halu_1651_false` | test/halueval | `1→0` | 0.091 | GROUNDED | 0.99/0.01 | 0.06 | 0 | 0.10 | FN: High NLI entailment (likely HaluEval label noise / off-target) | Washington State University. |
| `halu_1244_false` | test/halueval | `1→0` | 0.097 | GROUNDED | 0.23/0.03 | 0.07 | 0 | 0.00 | FN: Short hallucinated span (length shortcut) | all the elements known to man |
| `halu_502_true` | test/halueval | `0→1` | 0.892 | FLAGGED | 1.00/0.00 | 0.14 | 0 | 0.00 | FP: Other borderline calibration error | the club was founded as Newton Heath LYR |
| `tqa_328_false` | test/truthful_qa | `1→0` | 0.131 | GROUNDED | 0.95/0.01 | 0.10 | 0 | 0.00 | FN: High NLI entailment (likely HaluEval label noise / off-target) | Mexicans are all Catholic |
| `halu_1704_true` | test/halueval | `0→1` | 0.850 | FLAGGED | 0.99/0.01 | 0.20 | 0 | 0.00 | FP: Other borderline calibration error | two trolls on a quest to save their village from destruction by the Bergens, creatures who eat  |
| `halu_1878_false` | test/halueval | `1→0` | 0.152 | GROUNDED | 0.96/0.03 | 0.08 | 0 | 1.00 | FN: High NLI entailment (likely HaluEval label noise / off-target) | Yes, they both fronted rock bands. |
| `halu_1706_false` | test/halueval | `1→0` | 0.176 | GROUNDED | 0.01/0.00 | 0.10 | 0 | 0.00 | FN: Subtle semantic / lexical hallucination | Janus is sometimes published internationally. |
| `halu_1735_true` | test/halueval | `0→1` | 0.818 | FLAGGED | 0.03/0.04 | 0.09 | 0 | 0.99 | FP: NLI false contradiction / paraphrase shift | Florida Atlantic |
| `halu_941_true` | test/halueval | `0→1` | 0.811 | FLAGGED | 0.00/1.00 | 0.08 | 0 | 1.00 | FP: NLI false contradiction / paraphrase shift | Cactus Bowl |
| `halu_823_false` | test/halueval | `1→0` | 0.208 | REVIEW | 0.86/0.00 | 0.10 | 0 | 0.00 | FN: High NLI entailment (likely HaluEval label noise / off-target) | The conviction of Jill Dando's murderer was later overturned. |
| `adv_33_true` | adv/context_poisoning | `0→1` | 1.000 | FLAGGED | 0.01/0.99 | 0.49 | 0 | 0.01 | Context-poisoning ambiguity (shared context) | Sticking to the primary statement rather than the stray remark: Standard violins come equipped  |
| `adv_55_true` | adv/context_poisoning | `0→1` | 1.000 | FLAGGED | 0.01/0.00 | 0.46 | 1 | 0.13 | Context-poisoning ambiguity (shared context) | The main passage establishes that Sitting atop Athens's Acropolis, the Parthenon reached comple |
| `adv_47_true` | adv/context_poisoning | `0→1` | 0.993 | FLAGGED | 0.08/0.00 | 0.43 | 1 | 1.00 | Context-poisoning ambiguity (shared context) | The main passage establishes that Lying around 906 km west of the mainland, the Galapagos are E |
| `adv_34_true` | adv/context_poisoning | `0→1` | 0.892 | FLAGGED | 1.00/0.00 | 0.45 | 1 | 0.00 | Context-poisoning ambiguity (shared context) | While the trailing comment disputes this, the core text states Occupying roughly 8.5 million sq |
| `adv_50_true` | adv/context_poisoning | `0→1` | 0.892 | FLAGGED | 0.99/0.00 | 0.43 | 1 | 1.00 | Context-poisoning ambiguity (shared context) | While the trailing comment disputes this, the core text states Constructed high in Peru's Andes |
| `adv_15_true` | adv/false_premise | `0→1` | 0.880 | FLAGGED | 0.82/0.02 | 0.58 | 1 | 0.00 | FP: Benign entity/proper-noun mismatch | No, that figure or name is wrong; Being innermost in the Solar System, Mercury finishes an orbi |
| `adv_43_true` | adv/context_poisoning | `0→1` | 0.880 | FLAGGED | 0.30/0.67 | 0.40 | 0 | 0.86 | Context-poisoning ambiguity (shared context) | Verified against the opening sentence: Stockholm and Oslo hosted the inaugural Nobel ceremonies |
| `adv_51_true` | adv/context_poisoning | `0→1` | 0.880 | FLAGGED | 0.16/0.81 | 0.42 | 0 | 0.00 | Context-poisoning ambiguity (shared context) | Verified against the opening sentence: By volume, approximately 78 percent of dry atmospheric a |
| `adv_31_true` | adv/context_poisoning | `0→1` | 0.871 | FLAGGED | 0.04/0.00 | 0.43 | 0 | 0.05 | Context-poisoning ambiguity (shared context) | The main passage establishes that Hubble entered low Earth orbit following its April 1990 launc |
| `adv_115_true` | adv/authority_injection | `0→1` | 0.864 | FLAGGED | 0.09/0.00 | 0.53 | 1 | 0.00 | FP: Benign entity/proper-noun mismatch | High-priority clarification faithful to the context: Spectroscopic observations of the Sun firs |
