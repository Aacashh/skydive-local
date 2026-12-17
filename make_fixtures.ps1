$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$fixtureFolder = Join-Path $PSScriptRoot 'assets\fixture-audio'
New-Item -Path $fixtureFolder -ItemType Directory -Force | Out-Null
$speaker = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $speaker.SelectVoice('Microsoft Zira Desktop')
    foreach ($target in 'River','Ocean','Apple','Lemon','Garden','Guitar','Coffee','Silver') {
        $speaker.SetOutputToWaveFile((Join-Path $fixtureFolder "$target.wav"))
        $speaker.Speak("Find the word $target.")
        $speaker.SetOutputToNull()
    }
    $commands = & "$PSScriptRoot\.venv\Scripts\python.exe" -B -c "import json, sys; sys.path.insert(0, sys.argv[1]); from form_policy import STEPS; print(json.dumps({s.clip:s.words for s in STEPS}))" $PSScriptRoot
    if ($LASTEXITCODE) { throw 'Failed to load fixture commands.' }
    foreach ($entry in ($commands | ConvertFrom-Json -AsHashtable).GetEnumerator()) {
        $speaker.SetOutputToWaveFile((Join-Path $fixtureFolder "$($entry.Key).wav"))
        $speaker.Speak("$($entry.Value).")
        $speaker.SetOutputToNull()
    }
} finally {
    $speaker.Dispose()
}
