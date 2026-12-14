# M1 L1 build + geometric fusion + Poisson on the 5090 (Windows COLMAP 3.12.6).
# Refuses to run if outputs already exist. Copies only the selected 340 train
# images' geometric depth/normal maps from the full-A workspace, then fuses.
$ErrorActionPreference = 'Stop'
$COLMAP = 'D:\Applications\COLMAP-3.12.6\bin\colmap.exe'
$SRC  = 'D:\colmap_fullA\dense_2048'
$DST  = 'D:\colmap_fullA\L1_2048'
$log  = "$DST\build_and_fuse.log"

function Log($msg) {
    $t = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    Write-Host "[$t] $msg"
}

if (Test-Path "$DST\fused.ply") { Write-Host 'REFUSE: fused.ply already exists'; exit 3 }
New-Item -ItemType Directory -Force -Path $DST | Out-Null
Start-Transcript -Path $log -Append | Out-Null

try {
    $list = @(Get-Content "$DST\L1_fusion_train.txt" | Where-Object { $_ -match '\S' })
    Log ("fusion list: " + $list.Count + " images")
    if ($list.Count -lt 100) { throw "fusion list too small: $($list.Count)" }
    $uniq = $list | Select-Object -Unique
    if ($uniq.Count -ne $list.Count) { throw "duplicate entries in fusion list" }

    New-Item -ItemType Directory -Force -Path "$DST\sparse", "$DST\images", "$DST\stereo\depth_maps", "$DST\stereo\normal_maps" | Out-Null
    Log 'copying sparse model (5 bin files)...'
    Copy-Item -Path "$SRC\sparse\*.bin" -Destination "$DST\sparse\" -Force

    Log 'writing fusion.cfg...'
    Set-Content -Path "$DST\stereo\fusion.cfg" -Value $list -Encoding Ascii

    Log 'copying undistorted images...'
    $missing = @()
    foreach ($n in $list) {
        $p = "$SRC\images\$n"
        if (Test-Path -LiteralPath $p) {
            Copy-Item -LiteralPath $p -Destination "$DST\images\" -Force -ErrorAction Stop
        } else { $missing += $p }
        $p = "$SRC\stereo\depth_maps\$n.geometric.bin"
        if (Test-Path -LiteralPath $p) {
            Copy-Item -LiteralPath $p -Destination "$DST\stereo\depth_maps\" -Force -ErrorAction Stop
        } else { $missing += $p }
        $p = "$SRC\stereo\normal_maps\$n.geometric.bin"
        if (Test-Path -LiteralPath $p) {
            Copy-Item -LiteralPath $p -Destination "$DST\stereo\normal_maps\" -Force -ErrorAction Stop
        } else { $missing += $p }
    }
    $nImg  = (Get-ChildItem "$DST\images").Count
    $nDep  = (Get-ChildItem "$DST\stereo\depth_maps").Count
    $nNor  = (Get-ChildItem "$DST\stereo\normal_maps").Count
    Log ("copied: images=$nImg depth=$nDep normal=$nNor missing=$($missing.Count)")
    if ($missing.Count -gt 0) { $missing | Select-Object -First 5 | ForEach-Object { Write-Host "MISSING: $_" } }
    if ($nImg -ne $list.Count -or $nDep -ne $list.Count -or $nNor -ne $list.Count -or $missing.Count -gt 0) {
        throw "copy incomplete: images=$nImg depth=$nDep normal=$nNor"
    }

    Log 'running stereo_fusion (geometric)...'
    & $COLMAP stereo_fusion `
        --workspace_path $DST --workspace_format COLMAP `
        --input_type geometric --output_path "$DST\fused.ply" `
        --StereoFusion.min_num_pixels 3 --StereoFusion.max_image_size 2048
    if ($LASTEXITCODE -ne 0) { throw "stereo_fusion exit $LASTEXITCODE" }
    if (-not (Test-Path "$DST\fused.ply")) { throw 'fused.ply not produced' }
    $fs = (Get-Item "$DST\fused.ply").Length
    Log ("fused.ply bytes: " + $fs)
    if ($fs -lt 1000000) { throw "fused.ply suspiciously small: $fs" }

    Log 'running poisson_mesher depth=10 trim=10...'
    & $COLMAP poisson_mesher --input_path "$DST\fused.ply" `
        --output_path "$DST\meshed-poisson-d10t10.ply" `
        --PoissonMeshing.depth 10 --PoissonMeshing.trim 10
    if ($LASTEXITCODE -ne 0) { throw "poisson d10t10 exit $LASTEXITCODE" }

    Log 'running poisson_mesher depth=9 trim=10 (conservative comparison)...'
    & $COLMAP poisson_mesher --input_path "$DST\fused.ply" `
        --output_path "$DST\meshed-poisson-d9t10.ply" `
        --PoissonMeshing.depth 9 --PoissonMeshing.trim 10
    if ($LASTEXITCODE -ne 0) { throw "poisson d9t10 exit $LASTEXITCODE" }

    Get-ChildItem $DST -File | Select-Object Name, Length | Format-Table -AutoSize | Out-String -Width 120 | Write-Host
    Log 'BUILD_AND_FUSE_OK'
}
finally {
    Stop-Transcript | Out-Null
}
