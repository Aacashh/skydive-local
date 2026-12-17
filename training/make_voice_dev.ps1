$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$folder = Join-Path $PSScriptRoot '..\assets\voice-dev'
New-Item -Path $folder -ItemType Directory -Force | Out-Null
$speaker = [System.Speech.Synthesis.SpeechSynthesizer]::new()
try {
    $speaker.SelectVoice('Microsoft Zira Desktop')
    foreach ($item in (Import-Csv -LiteralPath (Join-Path $PSScriptRoot 'voice_dev.csv'))) {
        if ($item.id -notmatch '^[0-9]{2}$') { throw 'Invalid clip ID' }
        $speaker.SetOutputToWaveFile((Join-Path $folder "$($item.id).wav"))
        $speaker.Speak("$($item.command).")
        $speaker.SetOutputToNull()
        if ($item.field) {
            $value = $item.value
            if ($value -match '^[0-9]+$') {
                $digits = 'zero','one','two','three','four','five','six','seven','eight','nine'
                $value = ($value.ToCharArray() | ForEach-Object { $digits[[int]::Parse($_)] }) -join ' '
            }
            $speaker.SetOutputToWaveFile((Join-Path $folder "guided-$($item.id).wav"))
            $speaker.Speak("The new $($item.field.ToLowerInvariant()) is $value.")
            $speaker.SetOutputToNull()
            $speaker.SetOutputToWaveFile((Join-Path $folder "value-$($item.id).wav"))
            $speaker.Speak("$value.")
            $speaker.SetOutputToNull()
        }
    }
} finally {
    $speaker.Dispose()
}
