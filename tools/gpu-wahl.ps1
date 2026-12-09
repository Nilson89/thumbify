# Waehlt die Grafikkarte, fuer die install.bat PyTorch einrichtet.
# Schreibt eine Zeile "art|gfx|name|gb" (leere Felder als "-") in die Datei -Out (art = cuda, rocm oder none).
#
# - Beruecksichtigt nur Karten, die gerade im PC stecken (Win32_VideoController).
#   Prozessorgrafik, DisplayLink und Remote-Adapter werden uebergangen.
# - Mehrere passende Karten: die mit mindestens 30 GB Grafikspeicher gewinnt.
#   Bleibt es mehrdeutig, wird nachgefragt.
# - THUMBIFY_GPU=cuda oder =gfx1201 (usw.) erzwingt die Wahl, z. B. fuer Tests ohne passende Karte.
# - -Test "Name=GB;Name=GB" ersetzt die echte Kartenliste (nur zum Pruefen der Logik).
param([Parameter(Mandatory)][string]$Out, [string]$Test)

function Get-Kind([string]$name) {
    if ($name -match 'NVIDIA') { return @('cuda', '') }
    $gfx = switch -Regex ($name) {
        'R9700|RX 907\d'               { 'gfx1201'; break }
        'RX 906\d'                     { 'gfx1200'; break }
        'RX 79\d\d|W79\d\d|W78\d\d'    { 'gfx1100'; break }
        'RX 7[78]\d\d|W77\d\d'         { 'gfx1101'; break }
        default                        { '' }
    }
    if ($gfx) { return @('rocm', $gfx) }
    return $null
}

function Get-Cards {
    if ($Test) {
        return $Test -split ";" | ForEach-Object { $n, $g = $_ -split '='; [pscustomobject]@{ Name = $n; GB = [double]$g } }
    }
    # Grafikspeicher aus der Registry (Win32_VideoController.AdapterRAM endet bei 4 GB)
    $mem = @{}
    $key = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
    Get-ChildItem $key -ErrorAction SilentlyContinue | Where-Object PSChildName -match '^\d{4}$' | ForEach-Object {
        $p = Get-ItemProperty $_.PSPath -ErrorAction SilentlyContinue
        $q = $p.'HardwareInformation.qwMemorySize'
        if ($q -is [byte[]]) { $q = [BitConverter]::ToUInt64($q, 0) }
        if ($p.DriverDesc -and $q) { $mem[$p.DriverDesc] = [math]::Max([double]$mem[$p.DriverDesc], [math]::Round($q / 1GB)) }
    }
    Get-CimInstance Win32_VideoController | ForEach-Object {
        [pscustomobject]@{ Name = $_.Name.Trim(); GB = [double]$mem[$_.Name] }
    }
}

function Write-Result([string]$kind, [string]$gfx, [string]$name, $gb) {
    # leere Felder als '-', weil for /f in install.bat aufeinanderfolgende Trenner zusammenfasst
    $f = @($kind, $gfx, $name, "$gb") | ForEach-Object { if ($_) { $_ } else { '-' } }
    Set-Content -Path $Out -Value ($f -join '|') -Encoding Ascii
    exit 0
}

$force = $env:THUMBIFY_GPU
if ($force) {
    if ($force -eq 'cuda') { Write-Result 'cuda' '' "erzwungen: cuda" 0 }
    if ($force -match '^gfx\d+$') { Write-Result 'rocm' $force "erzwungen: $force" 0 }
    Write-Host "  [WARNUNG] THUMBIFY_GPU=$force ist unbekannt (erlaubt: cuda, gfx1201, gfx1200, gfx1100, gfx1101) und wird ignoriert."
}

$cands = @(Get-Cards | ForEach-Object {
    $k = Get-Kind $_.Name
    if ($k) { [pscustomobject]@{ Kind = $k[0]; Gfx = $k[1]; Name = $_.Name; GB = $_.GB } }
})

if ($cands.Count -eq 0) { Write-Result 'none' '' '' 0 }
if ($cands.Count -gt 1) {
    $big = @($cands | Where-Object GB -ge 30)
    if ($big.Count -ge 1) { $cands = $big }
}
if ($cands.Count -eq 1) { $c = $cands[0]; Write-Result $c.Kind $c.Gfx $c.Name $c.GB }

Write-Host ""
Write-Host "  Mehrere passende Grafikkarten gefunden. Auf welcher soll thumbify rechnen?"
for ($i = 0; $i -lt $cands.Count; $i++) {
    $gb = if ($cands[$i].GB) { "$($cands[$i].GB) GB" } else { "Speicher unbekannt" }
    Write-Host "    [$($i + 1)] $($cands[$i].Name) ($gb)"
}
while ($true) {
    Write-Host -NoNewline "  Nummer eingeben: "
    $a = [Console]::ReadLine()
    if ($null -eq $a) { Write-Result 'none' '' '' 0 }   # keine Eingabe moeglich
    $n = 0
    if ([int]::TryParse($a, [ref]$n) -and $n -ge 1 -and $n -le $cands.Count) {
        $c = $cands[$n - 1]; Write-Result $c.Kind $c.Gfx $c.Name $c.GB
    }
}
