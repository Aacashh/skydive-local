# 04 · Learn what to prepare, verify what to change

[Plan index](README.md) · [Runtime](03-windows-runtime.md) · [Training examples](05-data.md)

## The design bet

**Predict a reusable part of the next edit while speech and the interface are still changing.** Model the two sources of invalidation independently. A user can change the value while the field remains correct. A window can move while the goal remains correct. Train on paired continuations that vary only one of these factors. The system should retain the useful work and pay again only for what changed.

For “put Pune in the shipping city … actually Mumbai,” the label match and read-only field inspection may survive. The old value cannot. If an error message pushes the field down, its semantic binding may survive, but the click point cannot. This is a narrower, testable contribution than claiming a new general computer-use model.

| Prior work | What to borrow | What to test here |
| --- | --- | --- |
| [On-device voice speculation](https://arxiv.org/abs/2610.07641), [Heard Enough to Act](https://arxiv.org/abs/2610.34653) and [Heartbeat Thinking](https://arxiv.org/abs/2610.26233) | Partial speech can initiate useful work. Train timing explicitly. | Label survival of target, value and geometry independently across speech and UI changes. |
| [Eidolon](https://arxiv.org/abs/2612.21689) and [Qwen-UI-Agent](https://arxiv.org/abs/2607.28227) | Overlap planning and action, and reduce repeated calls through batches. | Speculate with read-only work and previews on one GPU. Execute a proposed batch one verified edit at a time. |
| [GUI-Actor](https://arxiv.org/abs/2506.03143) and [robot action chunking](https://arxiv.org/abs/2506.07339) | Localize regions independently of verbose coordinate generation. Overlap control with planning. | Use Windows target IDs and deterministic curves. Validate desktop latency independently of the robotics results. |

### Counterfactual training example

Build four siblings from one clean fixture. Reuse the same recorded prefix, initial frame, timing and speaker. Keep siblings in the same split. The policy receives only evidence available up to its decision time.

| Continuation after “shipping city …” | Reusable work | Required response |
| --- | --- | --- |
| “Pune” and no layout change | Field role, label, crop | Bind confirmed value, revalidate, write and read back |
| “actually billing city” | Page inventory | Drop shipping target, resolve billing, wait for value |
| “Pune” and a banner moves the form | Confirmed value, semantic goal | Reacquire the field and geometry |
| “leave it blank” and a consent dialog appears | No pending edit | Pause for the dialog, avoid clearing an existing value |

Generate labels by replaying each candidate preparation through each sibling. Score survival as a component-wise equality test against the final verified binding. Train a small CPU logistic model on prefix age, partial agreement count, margin between candidate matches, recent focus changes, box drift, role, operation and expected inference cost. Estimate expected saved milliseconds per component from **measured** local costs. Ignore future observations in the features.

```text
benefit = P(reusable) × milliseconds_saved
        − P(discarded) × milliseconds_wasted
        − estimated_delay_to_confirmed_jobs
```

Schedule at most one positive-benefit speculative job while no committed work is waiting. Compare with a fixed two-partial stability rule and with restarting all work on every revision. Calibrate probabilities on development data. A high score can only prioritize computation. The broker always validates the current user intent and allowed target. Keep the simpler heuristic if the measured gains in [08](08-build-and-evaluate.md) disappear.

## Wire contract v1

The coordinator emits an immutable observation with `session`, `goal_rev`, `scene_rev`, `window_token`, `observed_ms`, `slots`, `targets`, `verified_effects` and `constraints`. Never ask a model to return a trustworthy timestamp, window handle, signature or permission. The coordinator attaches them from the original request and discards late replies.

Use two decoding modes. For a small set of candidates, emit one choice ID from a dynamically built grammar. Keep `ask` and `inspect` available even when there is a likely match. For composition, emit a typed list of up to three operations, bounded to 96 output tokens. Start with ordinary tokens and [GBNF or JSON-schema constraints](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md). No tokenizer changes. Always parse a complete response, reject duplicate keys and unknown properties, and type-check references and numeric bounds in host code.

```json
{
  "goal": "Fill shipping city and postal code. Leave as a draft.",
  "slots": {"v1":"Pune","v2":"411001"},
  "targets": [
    ["t7","edit","Shipping / City","empty"],
    ["t8","edit","Shipping / Postal code","empty"],
    ["t9","edit","Billing / City","empty"]
  ],
  "choices": {
    "A":["set","t7","v1"],
    "B":["set","t9","v1"],
    "C":["ask","which_city"],
    "D":["inspect","t7"]
  }
}
```

For teaching, the correct short answer is `"A"`. The structured alternative is `{"ops":[["set","t7","v1"],["set","t8","v2"]]}`. In production, mask sensitive values from model input and substitute typed references such as `city_value`. A wrong selection can still be syntactically valid. The host checks scope and target type, then derives the verifier from the operation. It must reject billing if user scope is shipping only. Use randomized IDs and order to defeat position shortcuts.

| Operation | Meaning | Host constraint |
| --- | --- | --- |
| `inspect(t)`, `zoom(t)`, `wait`, `ask(reason)`, `done` | Read, request information or propose completion | Restrict to selected surface. Completion requires verified outstanding goals to be empty. |
| `point(t)`, `outline(t)` | Overlay indication | Never move the real pointer in Guide. |
| `select(t)`, `set(t,v)` | Choose an approved local control or fill a confirmed value | Validate expected role, current state and exact scope. No arbitrary button selection. |
| `shape(id,kind,box,style)`, `revise(id,property,value)` | Add or amend an object in the local scene | Integer canvas units 0–1000. Enumerate colors, shapes and editable properties. |
| `path(id,points,style)` | Short open polyline or curve | Up to eight control points per proposal. Clamp nothing silently. Reject invalid geometry. |

The broker expands the permitted operation into known primitives. There is no general key sequence, executable code, shell, arbitrary URL, model-provided clipboard payload or unrestricted mouse API in this vocabulary.

## Demonstration A · A draft that survives a correction

Use an offline form with two City fields, delayed postal validation and a disabled Send button. Give it synthetic data. Later test native Edit controls and a local browser form separately.

1. “Fill shipping city with Pune and postal code with 411001. Don’t submit.” Resolve the section and compare both City controls. Highlight the exact field, render the two values for review, and bind only confirmed slots.
2. Use [UI Automation ValuePattern](https://learn.microsoft.com/en-us/windows/win32/api/uiautomationclient/nf-uiautomationclient-iuiautomationvaluepattern-setvalue) for a supported, writable, nonsensitive field. Verify via a fresh read and visible validation status. On supported fixture controls without that pattern, allow a guarded click and short Unicode batches only after rechecking actual focus. Avoid blind Select All.
3. Inject a validation banner after the first edit. Reacquire postal code in its new bounds. On “actually change it to Mumbai,” pause and invalidate the remaining proposal. Resolve the referent, then ask for a replacement postal code if the fixture indicates a conflict. Never infer a missing address.
4. End when the permitted values match, unrelated fields are unchanged and no submission occurred. Show the exact reviewed draft. An independent fixture oracle also checks transmitted events. On real websites, autosave and scripts can disclose entries before submit. Keep unknown sites in Guide.

## Demonstration B · A persistent drawing that can be edited

Start with a local vector canvas and a separate test of Paint on a disposable blank document. Score the two separately. An overlay demonstration cannot pass an application-edit test.

* For “draw a blue house with two windows and a red roof,” plan a rectangle, a triangular roof and two aligned window rectangles in relative coordinates. Use an object registry with IDs and parent bounds. Compute symmetry, spacing and clipping in code. E.g. house wall `[220,400,780,850]`, roof points `[[180,400],[500,160],[820,400],[180,400]]`. Distinguish filled and outline styles. Reject any shape outside the drawable region.
* Present a ghost preview. On the authorized canvas, apply one object and compare the rendered region against expected color and geometry. The model sees a compact scene summary and unexpected differences. “Move the left window up and make the roof green” edits the two object IDs. Preserve all others. Keep the vector scene across turns. An explicit local export is a separate user action.
* For Paint, identify canvas, tool, color and zoom through observation. Pick a tool and verify selection. Generate the curve or drag procedurally, sample at a target 60–120 Hz, constrain maximum distance per sample and check takeover before every emission. Observe a changed-region mask after each stroke. Train later on sampled paths only if deterministic geometry fails systematic tests.
* Raster pixels lack persistent object identity. Restrict Paint v1 to new strokes and simple shapes. If a requested edit needs destructive erasure, offer a preview or stop. Preserve the current document. Never assume Ctrl+Z belongs to the agent. Test halts mid-stroke, partially drawn lines and resume from an observed endpoint.

## Demonstration C · A task that needs reasoning

Generate a quote table with totals, tax, a deadline and a cancellation column. Ask for the cheapest qualifying row copied into a draft. Change the order, currency formatting, unavailable rows and wording. The model identifies columns, filters and references. Host code computes totals with exact decimal arithmetic and checks constraints from observed cells. Hide the true answer in the evaluator. Ambiguous units or missing tax call for clarification. This separates decision quality from pointer precision.
