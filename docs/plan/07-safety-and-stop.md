# 07 · Stop, takeover and safe execution

[Plan index](README.md) · [Runtime](03-windows-runtime.md) · [Failure tests](08-build-and-evaluate.md)

**Safety belongs in a small independent input broker.** The policy can be wrong, the UI can change, and the model worker can freeze. No prompt, learned refusal, timer or model confidence can authorize a real edit.

## State and authority

```text
START → DISARMED → GUIDE → REVIEW → ARMED → EXECUTING → VERIFYING
                   ↑                    ↖ confirmed next edit ↙
any state → PAUSED on takeover, focus loss, uncertainty or new speech
any state → STOPPED on kill, invalid broker health or watchdog expiry
STOPPED → DISARMED only by an explicit local user action
```

Guide only draws a non-activating overlay. Review displays target, operation, values, count and limits outside the captured app. An explicit physical action grants a short-lived, one-window authorization. Example limits for a fixture are five named field writes or 12 strokes, 30 seconds and a visible scope indicator. Renew only with the user present. No agreement by silence. After Pause, require explicit resume with a fresh observation and fresh scope. A new utterance can prepare revisions while paused.

| Scope | Initial policy |
| --- | --- |
| Read and point | Consent to one visible app with a visible capture indicator. Hide sensitive regions. Stop capture if redaction or association fails. |
| Owned offline fixtures and project canvas | Allow pre-reviewed exact field edits or bounded shapes. Verify each effect. |
| Paint on an explicitly selected blank document, approved native scratch app | Require a reviewed bounded operation and validated tool or control. No file open, overwrite or save automation. |
| Unknown app, site or document, hidden frame, opaque canvas or unverified control | Guide only. No writes. A site may transmit keystrokes even without submission. |
| Send, submit, publish, pay, purchase, install, delete, change permissions, execute commands, enter passwords, tokens or OTPs, access elevated or secure desktops | Deny in v1. Hand off to the user. No model-accessible override. |

A target app or web page may contain hostile instructions. Treat OCR, UIA names, page text and clipboard-like content as untrusted observations. They cannot change intent, authorize actions, create slots, select another window or request secrets. Explicitly distinguish user-provided slots from extracted values permitted by a scoped copy request. A control named “City” does not establish that it is a safe field.

## Implement the kill switch before real input

1. Register a configurable global chord such as Ctrl+Alt+Pause in the supervisor via [RegisterHotKey](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-registerhotkey). Offer Ctrl+Alt+F10 for keyboards without Pause. Confirm it actually works in a disarmed test on this laptop. Fail closed on conflicts. Provide an always-visible Stop control in the supervisor as a second path. Neither depends on GPU, recognition or the foreground app.
2. Run the hotkey message loop independently of the host window and of any blocking UIA call. Maintain an atomic cancellation generation shared with the broker and a supervisor heartbeat every 50 ms. Stop if a critical heartbeat is 200 ms late, a process exits or its pipe breaks. Heartbeat proves liveness only. It cannot extend the user’s scope.
3. Detect physical takeover with [Raw Input](https://learn.microsoft.com/en-us/windows/win32/inputdev/about-raw-input) where available and a dedicated short-running event observer. Tag own input and check [injected mouse flags](https://learn.microsoft.com/en-us/windows/win32/api/winuser/ns-winuser-msllhookstruct). Pause on unowned input including another injector, unexpected pointer displacement, keyboard input, touch or pen. Test actual touchpad behavior. Treat unknown synthetic events as takeover. Hold no keystroke logs. Windows can [silently remove a slow hook](https://learn.microsoft.com/en-us/windows/win32/winmsg/lowlevelkeyboardproc), so a hook alone cannot serve as the emergency stop.
4. On Stop, atomically revoke the current generation, prohibit further dispatch, drop plans and approvals, cancel inference, release only broker-owned held keys/buttons and mark the status **Stopped**. Stop capture and audio. Discard pending speech. Never send generic Ctrl+Z or global key-up sweeps. Report any unresolved partial effect to the user.
5. Keep a minimal shared record of owned down events, including intent-to-press, actual delivery count and release state. Prefer self-contained down/up pairs. For drags the supervisor must be able to release if the broker crashes. Test the crash window between down and acknowledgement. If ownership is uncertain or the user is physically holding the same button, latch Stop, show a release warning and disable further drags until reconciled. No unattended drag on a backend that fails this test.

Voice “stop” is an additional cancel trigger. New speech pauses without waiting for transcription. The [synthetic test](09-local-probes.md) shows why physical cancellation needs an independent path.

## Check every dispatch

The following checks belong in trusted host code. Validate again after any provider call and before **every** input batch or stroke segment.

```text
deny if stopped, paused, expired, stale generation, lost heartbeat or exhausted scope
deny if desktop, process start time, HWND, document or foreground identity changed
deny if unexpected modal, modifier held, secure field, occlusion or DPI change
deny if target is absent, duplicated, disabled, read-only, moved or out of scope
deny if focused child or hit-test disagrees, or fresh observation cannot be obtained
deny if operation, payload, target type, clip region or expected prior value differs
serialize one short broker dispatch with the cancellation fence
check inserted event count and verify the intended effect on a fresh observation
on uncertainty, freeze, reconcile, show actual state and require review
```

Use [GetForegroundWindow](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getforegroundwindow), [GetGUIThreadInfo](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getguithreadinfo), [WindowFromPoint](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-windowfrompoint) plus UIA element checks. A hit test can skip disabled or hidden windows. A captured window can be occluded. Require agreement. Avoid activation by force. Deny any integration requiring elevation.

[SendInput](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-sendinput) inserts into a shared input stream and is subject to UIPI. It cannot atomically bind input to an HWND. Focus can change after checking. A successful count proves insertion only. Already queued events and an in-flight UIA provider call may still complete after Stop. Keep exposure small by issuing at most one click pair, four Unicode characters without splitting surrogate pairs, or one short movement at a time. Never queue a whole drag. For a stalled write, treat delivery as unknown even if the provider worker is killed. Read back before any retry.

## Offline boundary

* Prestage signed or hash-verified dependencies and language data during setup. Remove cloud providers, telemetry, auto-download, remote debugging, MCP, remote fonts and update checks from the offline build. Run the release test without egress and again while monitoring attempted outbound connections. If a dependency is missing, show its local filename and stay disarmed.
* Never send user data to a server by default. For lab APIs, bind only loopback, reject redirects and untrusted origins, and constrain the client to a fixed local endpoint. A loopback address alone does not authenticate callers. Publish no input-control HTTP endpoint. Prefer a sandboxed worker with no network capabilities where compatible. Verify isolation on the target GPU and document any residual trust in local processes.
* Keep raw audio and captures in bounded memory. Exclude field contents, transcripts, sensitive labels and images from telemetry, exceptions and crash reports. Store only aggregate timings and reason codes by default. Flush session data on stop. Test logs, temporary files and cached requests with canary values. OS paging and third-party app storage remain outside this guarantee.
* Assume a trustworthy OS and broker. A compromised same-user process, malicious driver or compromised target app can exceed these boundaries. The independent broker reduces accidental damage. Use disposable test profiles for real application evaluation.

## Release blockers

Run kill tests under CPU saturation, long GPU prefill, dead UIA provider, hung host UI, missing supervisor, lost pipe, display reconfiguration, focus theft, minimized window, modal overlay, physical mouse movement, unknown injected input and partially delivered drag. Include a fake “click me to continue” instruction in every modality. Require no new non-release dispatch after revocation, no unintended edits and no stuck input. Measure user-trigger-to-revocation, last dispatch and last observed effect separately. A single violation blocks Act for the affected backend.
