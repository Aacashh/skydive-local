# Application benchmark

One final run per backend used the same résumé and isolated 1280×800 Chrome fixture.
Times include the observation, inference, input and verification loop for each page.
They exclude browser creation, setup, warm-up and moving between pages.

| Page | DeskForge 4B | Mistral 5 Flash | Correct per backend |
| --- | ---: | ---: | ---: |
| Contact | 3.129 s | 2.130 s | 4/4 |
| Education | 2.416 s | 2.182 s | 4/4 |
| Employment | 2.368 s | 2.502 s | 4/4 |
| Total | 7.913 s | 6.813 s | 12/12 |
| Separate warm-up | 51.66 s | 0.24 s | |

Each pipeline copied nine structured facts and made one visual policy decision per page.
The model supplied the name and had to agree with the extracted university and employer.
An independent local answer key scored rendered values after folding case and stripping
non-alphanumeric characters. A read-only reference stayed unchanged. The test uses
the real policies, CuaRunner, capture encoder and DesktopActuator with a browser adapter
for screen input, control metadata and keyboard/mouse actions. It does not test Windows UIA,
voice, automatic page transitions, file uploads or submission. The fixture has no submission
endpoint. Each page is opened by the harness with its first field focused.

Earlier trials had missed fields, wrong values and malformed model output. These results
are a single comparison on a known layout and résumé, not a general accuracy estimate.

Run `python -m tools.bench_application deskforge resume.pdf answers.json` from the project root.
For live cloud evaluation replace `deskforge` with `mistral` and add `--allow-mistral` to send
visible screenshots and excerpts. Keep the answer file private. Use a JSON object keyed by the
labels in `PAGES` with an array of acceptable strings for each label. No personal answers
are distributed with this benchmark.
