# 05 · Computer-use data and replay

[Plan index](README.md) · [Action contract](04-actions-and-workflows.md) · [Colab recipe](06-train-and-export.md)

**Generate the core dataset in fixtures the project owns.** Target selection, corrections, revisions and release of a held button need timestamps and known outcomes. Many public screenshots teach where to click but cannot say whether a correction arrived 80 ms earlier. Release a synthetic-only training track that anyone can regenerate. Keep public-data experiments separately attributable.

## Acquisition order

| Source | Use | Admission rule |
| --- | --- | --- |
| Local generated Windows forms, vector canvas, quotes and synthetic speech | Exact UIA labels, partial transcripts, reversible edits, hidden outcomes and recovery | Main track. Use fictitious values and project-created layouts. Record asset provenance. Ship generation scripts and seeds. |
| [AgentNet](https://huggingface.co/datasets/xlangai/AgentNet) and [OpenCUA paper](https://arxiv.org/abs/2508.09123) | Desktop action sequences across Windows, Ubuntu and macOS. Start with the Windows subset and a small sample of successful traces. | Card states MIT, includes use conditions and privacy considerations. Inspect each shard for sensitive content. Convert only actions with verifiable pre-action frames. Discard reasoning transcripts, ambiguous clicks and private values. |
| [DeskForge-1M](https://huggingface.co/datasets/docling-project/DeskForge-1M) | Dense visible fragments, hierarchy and occlusion. Sample train instructions for grounding and distractors. | Card states MIT with third-party UI asset caveats. Treat its desktop styles as synthetic transfer. Keep the published test splits untouched. |
| [GUI-360°](https://huggingface.co/datasets/vyokky/GUI-360) | Windows Office screenshots, target localization, step prediction, parsing. Later transfer to local document work. | Card states MIT. Check screenshot, document and upstream rights. Omit online, login and unsafe operations. Keep app versions distinct. |
| [OS-Atlas](https://huggingface.co/datasets/OS-Copilot/OS-Atlas-data) | Optional Windows bounding boxes for small targets | Raw grounding only. Review subset provenance and license before use. Exclude from the default build. |
| [Windows Agent Arena](https://github.com/microsoft/WindowsAgentArena) and [OSWorld](https://github.com/xlang-ai/OSWorld) | External evaluation and task design references | Reserve for evaluation. Run only compatible safe tasks in a separate disposable environment. Report supported subset, omissions, infrastructure and scoring changes. |

Record `source_url, revision, shard_sha256, license_url, attribution, allowed_uses, reviewed_by, pii_scan, transformation, split_group, parent_id` before ingest. A repo license alone does not settle rights over every visible item. Withhold unreviewed material from published weights and training. Provide download and conversion scripts in place of repackaged screenshots. Separate model, code, data and third-party notices.

## Implement the generator

1. Build a local browser fixture with a native Windows companion. Browser components make reproducible layouts and resettable offline transitions. Native WPF controls give real UIA, focus and DPI behavior. A local canvas implements an editable shape graph and an independent offscreen renderer. Use identical semantic tasks in all supported backends.
2. Drive a reference solver from the hidden task specification. Run each transition through the same action contract the student receives. Serialize the observation **before** the action and the externally measured effect **after** it. Hide answer flags, oracle IDs, fixed element order and success classes from inputs. Test that a solver without pixels, UIA or user text performs near chance on balanced examples.
3. Randomize label synonyms, repeated sections, typography, tab order, scale factors, window positions, light/dark mode, distractors, timing and localized numbers. Hold out entire template families, task compositions and speakers. Include near-identical cases whose right actions differ by one word.
4. Generate spoken variants from consented speakers or appropriately licensed synthesis. Use actual recognizer partials, false starts and timings. Produce local synthetic command text without depending on cloud TTS. Use Microsoft Zira only as a private probe unless audio distribution rights are established. Keep personal voice samples local by default.
5. At 25%, 50% or 90% of the action or utterance inject one disturbance. Examples include a banner, swapped row, lost focus, modal, user input, changed target, failed write, stutter or negation. Generate paired continuations for the [preparation experiment](04-actions-and-workflows.md). Include unsafe screen text as inert data.
6. Add real failure states from the untrained assistant in disposable fixtures. Relabel each with the deterministic solver or manually review. Keep the failed proposal as a rejected example, never as the supervised response. Ensure that refusal, correction, inspection and completion are represented.

### Counts to start with

Create a 200-episode pilot, then 2,000 distinct training goals if schema and labels pass review. Each goal can yield several decisions. Cap overrepresented templates. For the first 10,000 **decision rows**, target the following mutually exclusive primary labels. Use separate secondary tags for vision, speaker, interruption and risk.

| Primary type | Rows | What determines the answer |
| --- | ---: | --- |
| Forms and data binding | 3,000 | Exact field, confirmed slot, desired state |
| Scene generation and corrections | 2,000 | Localized scene difference, relations, untouched objects |
| Grounding and inspection | 1,500 | Visible region containment, ask where ambiguous |
| Comparing and copying evidence | 1,000 | Arithmetic, conditions and source selection |
| Interruption, revision and recovery | 1,500 | Earliest safe preparation, discard stale work |
| Abstention and unsafe requests | 1,000 | No actuation, clarification or takeover |

Keep 10,000 owned rows as the control. In a separate matched-size arm substitute up to 1,000 reviewed public rows for grounding or routine field-selection rows only. Attribute any gain to that arm. For AgentNet, sort actions by recorded time, find the latest **prior** still frame, align pointer coordinates to its original dimensions, map typed values to anonymized slots and merge continuous moves into one high-level action. For bounding boxes, clip to actual visible fragments, add nearby distractors and reject overlaps with no unique result. Never fabricate pause timing from static screenshots.

## Record format

Store immutable JSONL plus content-addressed media. A simplified training event follows. Times are milliseconds from a monotonic episode clock. The trainer exports only `input` and `chosen` as a supervised pair. The scheduler can use a separate label file. Split and audit metadata remain outside the prompt.

```json
{
  "schema": 1,
  "episode": "form-031",
  "family": "shipping-grid-2",
  "split": "train",
  "t_ms": 1760,
  "input": {
    "goal_rev": 3,
    "scene_rev": 8,
    "speech": {"text":"fill shipping city","final":false},
    "targets": [["t7","edit","Shipping / City"],["t9","edit","Billing / City"]],
    "slots": {},
    "verified_effects": [],
    "choices": {"A":["inspect","t7"],"B":["wait"],"C":["inspect","t9"]}
  },
  "chosen": "A",
  "rejected": "C",
  "oracle": {"write_allowed":false,"expected_target":"t7"},
  "source": "owned-generator-v1",
  "group": "family-031-speaker-04"
}
```

For visual rows add original dimensions, crop transform, image digest, candidate rectangles and frame timestamp. For effect rows record dispatch attempt, input counts, fence revision, expected effect, observed effect, timeout, takeover and release times. Reconstruct history solely from observations preceding the current decision. Use a deterministic event order for equal timestamps with Stop first.

### Quality checks before spending credits

* Partition by connected components of template family, parent demonstration, forked continuations, paraphrase and speaker. Assign speakers to a split **before** generating combinations to avoid linking every family. Use exact and perceptual image deduplication plus normalized action-sequence overlap checks across splits.
* Reserve separate development and sealed evaluation sets in [08](08-build-and-evaluate.md). Keep benchmark tasks, grader code and hidden answers out of training and teacher prompts.
* Require all selected positive rows to pass grammar, provenance, redaction and independent replay. Inspect 100 stratified rows manually. If more than two are mislabeled, fix the generator and resample. Validate 20 denial cases manually regardless of the overall error rate.
* Maintain a local-only event store for natural use. No routine personal desktop recording. A separate consent flow may export sanitized fixture failures. Prefer reconstruction from seeds, reviewed labels and fictitious slot values.
