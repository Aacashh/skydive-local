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
} finally {
    $speaker.Dispose()
}
