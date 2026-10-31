# Samples one process's own GPU memory counters about once a second, for the Z-188 bank session.
#
# One JSON line per sample: {"t": <epoch seconds, the time of the reading>, "dedicated_mb": N, "shared_mb": N}, summed over the
# process's adapters. This is the OS (WDDM) counter `\GPU Process Memory(pid_<PID>_*)`, the same one tools\ops\gpu_lease.py reads, but
# for one process and at 1 Hz instead of every 5 to 8 seconds: the core's decode window is about five seconds long, and a sampler that
# slow can sit on both sides of it without ever seeing the memory the resident bank gave back. No GPU is touched.
#
#   bank_sampler.ps1 -ProcessId <core pid> -Out core_samples.jsonl [-Seconds 1800]
param(
    [Parameter(Mandatory = $true)][int]$ProcessId,
    [Parameter(Mandatory = $true)][string]$Out,
    [int]$Seconds = 1800
)
$ErrorActionPreference = 'SilentlyContinue'
$epoch = [DateTime]::SpecifyKind([DateTime]'1970-01-01', [DateTimeKind]::Utc)
$inv = [Globalization.CultureInfo]::InvariantCulture
$deadline = (Get-Date).AddSeconds($Seconds)
$paths = @("\GPU Process Memory(pid_${ProcessId}_*)\Dedicated Usage", "\GPU Process Memory(pid_${ProcessId}_*)\Shared Usage")
$writer = New-Object System.IO.StreamWriter($Out, $false, (New-Object System.Text.UTF8Encoding($false)))
$writer.AutoFlush = $true
try {
    # Get-Counter ends when no instance matches yet (the process has not touched the card) or when the process is gone: ask again until the deadline
    while ((Get-Date) -lt $deadline) {
        Get-Counter -Counter $paths -SampleInterval 1 -Continuous | ForEach-Object {
            $d = 0.0; $s = 0.0
            foreach ($c in $_.CounterSamples) {
                if ($c.Path -like '*dedicated usage') { $d += $c.CookedValue }
                elseif ($c.Path -like '*shared usage') { $s += $c.CookedValue }
            }
            $t = [math]::Round(($_.Timestamp.ToUniversalTime() - $epoch).TotalSeconds, 2)
            $writer.WriteLine(('{{"t": {0}, "dedicated_mb": {1}, "shared_mb": {2}}}' -f $t.ToString($inv), ([math]::Round($d / 1MB, 1)).ToString($inv), ([math]::Round($s / 1MB, 1)).ToString($inv)))
            if ((Get-Date) -gt $deadline) { exit 0 }
        }
        Start-Sleep -Seconds 1
    }
}
finally {
    $writer.Dispose()
}
