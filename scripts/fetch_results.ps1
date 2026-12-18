# Waits on the PC until a run on the Vast instance has written its results package, then downloads
# it to Downloads. Needs the key loaded in the Windows ssh-agent (no passphrase prompt possible here):
#
#   Start-Service ssh-agent        (once; may need an admin PowerShell: Set-Service ssh-agent -StartupType Manual)
#   ssh-add $env:USERPROFILE\.ssh\id_ed25519
#   powershell -ExecutionPolicy Bypass -File scripts\fetch_results.ps1 -Tag h8_decay9155_b2_0.999
#
# Launch the run with AUTO_STOP_DELAY=1800 so the instance stays on ~30 min after it finishes
# (this script checks every 5 min). It only reads and downloads; it never stops or destroys anything.
param(
    [Parameter(Mandatory = $true)][string]$Tag,          # e.g. h8_decay9155_b2_0.999
    [string]$Address = "223.166.245.253",
    [int]$Port = 21160,
    [int]$IntervalSeconds = 300,
    [int]$MaxHours = 12,
    [string]$Log = "runs/h8_3090.log",
    [string]$Destination = (Join-Path $env:USERPROFILE "Downloads")
)

$remote = "/workspace/ProjectFDS"
$package = "runs/${Tag}_results.tar.gz"
$sshOptions = @("-p", "$Port", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20")
$deadline = (Get-Date).AddHours($MaxHours)

# Fail now, not in 6 hours, if the key is not usable without a passphrase.
& ssh @sshOptions "root@$Address" "true" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERRORE: ssh non riesce a collegarsi senza passphrase. Avvia ssh-agent e fai ssh-add (vedi in cima allo script)."
    exit 1
}
Write-Host "$(Get-Date -Format 'HH:mm') In attesa di $package (controllo ogni $IntervalSeconds s, al massimo $MaxHours h)..."

while ((Get-Date) -lt $deadline) {
    & ssh @sshOptions "root@$Address" "grep -q 'DONE -> runs/${Tag}_summary.md' $remote/$Log && test -f $remote/$package" 2>$null
    if ($LASTEXITCODE -eq 0) {
        & scp -P "$Port" -o BatchMode=yes "root@${Address}:$remote/$package" "$Destination\" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $file = Join-Path $Destination "${Tag}_results.tar.gz"
            Write-Host "$(Get-Date -Format 'HH:mm') SCARICATO: $file"
            [console]::beep(880, 400); [console]::beep(1175, 400)
            exit 0
        }
        Write-Host "$(Get-Date -Format 'HH:mm') pacchetto pronto ma download fallito, riprovo..."
    } else {
        Write-Host "$(Get-Date -Format 'HH:mm') non ancora pronto (o istanza non raggiungibile)"
    }
    Start-Sleep -Seconds $IntervalSeconds
}
Write-Host "Tempo massimo scaduto senza pacchetto: controlla l'istanza su Vast."
exit 2
