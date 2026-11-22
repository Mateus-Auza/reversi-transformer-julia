
# update_project_review.ps1
# Run from anywhere; paths are relative to the project root.

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$review = Join-Path $root "project_review"

New-Item -ItemType Directory -Force -Path $review | Out-Null

Push-Location $root

try {
    # 1. Generate project context
    $files = @(
        "README.md",
        "Project.toml",
        "src/HomeworkAD.jl",
        "src/flatten.jl",
        "src/forward.jl",
        "src/reverse_vectorized.jl",
        "src/reversi.jl",
        "src/wthor.jl",
        "src/board_transformer.jl",
        "scripts/prepare_reversi_data.jl",
        "scripts/train_transformer.jl",
        "src/positional_player.jl",
        "scripts/evaluate_transformer.jl",
        "scripts/benchmark_ad_scaling.jl",
        "scripts/benchmark_training_gradients.jl",
        "scripts/overfit_small_dataset.jl",
        "scripts/play_transformer_gui.jl",
        "test/runtests.jl",
        "test/models.jl",
        "test/test_attention.jl",
        "test/test_move_selection.jl",
        "test/test_checkpoint.jl",
        "test/test_board_gradients.jl"
    )

    $context = Join-Path $review "project_context.txt"

    "PROJECT STRUCTURE`r`n" |
        Set-Content $context -Encoding utf8

    tree /F /A |
        Out-File $context -Append -Encoding utf8

    foreach ($file in $files) {
        if (Test-Path $file) {
            "`r`n==================================================" |
                Add-Content $context
            "FILE: $file" | Add-Content $context
            "==================================================" | Add-Content $context

            Get-Content $file | Add-Content $context
        }
        else {
            Write-Warning "Missing file: $file"
        }
    }

    # 2. Copy existing training history
    $history = "checkpoints/board_transformer_full_history.csv"

    if (Test-Path $history) {
        Copy-Item $history (
            Join-Path $review "training_results.csv"
        ) -Force
    }
    else {
        Write-Warning "Training history not found."
    }

    # 3. Record Git state
    $gitInfo = Join-Path $review "git_status.txt"

    @(
        "=== CURRENT BRANCH ==="
        (git branch --show-current)
        ""
        "=== STATUS ==="
        (git status)
        ""
        "=== RECENT COMMITS ==="
        (git log --oneline -5)
    ) | Set-Content $gitInfo -Encoding utf8

    # 4. Run tests

    Write-Host "Running Julia tests..."

    $testOutput = Join-Path $review "test_results.txt"
    $stdout = Join-Path $review "test_stdout.txt"
    $stderr = Join-Path $review "test_stderr.txt"

    $testCommand = 'using Pkg; Pkg.test()'

    try {
        $process = Start-Process `
            -FilePath "julia.exe" `
            -ArgumentList @("--project=.", "-e", "`"$testCommand`"") `
            -WorkingDirectory $root `
            -RedirectStandardOutput $stdout `
            -RedirectStandardError $stderr `
            -Wait `
            -PassThru `
            -NoNewWindow

        # Combine both streams into one review file.
        Get-Content $stdout, $stderr |
            Set-Content $testOutput -Encoding utf8

        if ($process.ExitCode -ne 0) {
            Write-Warning "Julia tests failed. Check test_results.txt."
        }
        else {
            Write-Host "Julia tests passed."
        }
    }
    finally {
        # Remove temporary output files.
        Remove-Item $stdout, $stderr -Force -ErrorAction SilentlyContinue
    }

    # 5. Run benchmarks
    Write-Host "Running benchmarks..."

    $benchmarkOutput = Join-Path $review "benchmark_results.txt"

    "=== AD SCALING BENCHMARK ===" |
        Set-Content $benchmarkOutput -Encoding utf8

    & julia --project=. scripts/benchmark_ad_scaling.jl *>&1 |
        Out-File $benchmarkOutput -Append -Encoding utf8

    if ($LASTEXITCODE -ne 0) {
        Write-Warning "AD scaling benchmark failed."
    }

    "=== TRANSFORMER GRADIENT BENCHMARK ===" |
        Add-Content $benchmarkOutput

    & julia --project=. scripts/benchmark_training_gradients.jl *>&1 |
        Out-File $benchmarkOutput -Append -Encoding utf8

    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Transformer gradient benchmark failed."
    }

    # 6. Finish
    Write-Host ""
    Write-Host "Project review updated."
    Write-Host "Folder: $review"
}
finally {
    Pop-Location
}

# ============================================================
# TRANSFORMER PERFORMANCE EVALUATION
# ============================================================

Write-Host "Evaluating transformer performance..."

$evaluationOutput = Join-Path $review "evaluation_results.txt"
$evaluationStdout = Join-Path $review "evaluation_stdout.tmp"
$evaluationStderr = Join-Path $review "evaluation_stderr.tmp"

$evaluationProcess = Start-Process `
    -FilePath "julia.exe" `
    -ArgumentList @(
        "--project=.",
        "scripts/evaluate_transformer.jl"
    ) `
    -WorkingDirectory $root `
    -RedirectStandardOutput $evaluationStdout `
    -RedirectStandardError $evaluationStderr `
    -Wait `
    -PassThru `
    -NoNewWindow

Get-Content $evaluationStdout, $evaluationStderr |
    Set-Content $evaluationOutput -Encoding utf8

Remove-Item $evaluationStdout, $evaluationStderr -ErrorAction SilentlyContinue

if ($evaluationProcess.ExitCode -ne 0) {
    Write-Warning "Transformer evaluation failed. See evaluation_results.txt."
}
else {
    Write-Host "Transformer evaluation completed successfully."
}


# Update everythinng with one command in powershell
"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\update_project_review.ps1
"